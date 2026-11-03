"""Prepare a deterministic special-token sample and verify saved adapter rows."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct


OFFICIAL_TOKENS = [f"<|{i}|>" for i in range(100)]
TOKEN = OFFICIAL_TOKENS[-1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_blob_sha1(path):
    raw = Path(path).read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()


def prepare(source, output):
    source = Path(source)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("The fixed source sample is empty")
    occurrences = 0
    for row in rows:
        messages = row.get("messages")
        if not isinstance(messages, list):
            raise ValueError("Expected messages-form fixed training examples")
        assistant = [m for m in messages if m.get("role") == "assistant"]
        if not assistant or not all(isinstance(m.get("content"), str) for m in assistant):
            raise ValueError("Every example must contain assistant text targets")
        for message in assistant:
            message["content"] = message["content"].rstrip() + " " + TOKEN
            occurrences += 1
    data_path = output / "train.jsonl"
    data_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    token_path = output / "tokens.txt"
    token_path.write_text("\n".join(OFFICIAL_TOKENS) + "\n")
    official_blob_sha1 = git_blob_sha1(token_path)
    if official_blob_sha1 != "93d54b33ba4bdb2d01e326632a34868a6f811edc":
        raise ValueError("Generated token list differs from the fixed official Swift file")
    report = {
        "source": str(source),
        "source_sha256": sha256(source),
        "derived_dataset": str(data_path),
        "derived_dataset_sha256": sha256(data_path),
        "token_file": str(token_path),
        "token_file_sha256": sha256(token_path),
        "token_file_git_blob_sha1": official_blob_sha1,
        "token": TOKEN,
        "official_token_count": len(OFFICIAL_TOKENS),
        "examples": len(rows),
        "assistant_target_occurrences": occurrences,
        "all_targets_contain_token": all(
            TOKEN in message["content"]
            for row in rows for message in row["messages"] if message.get("role") == "assistant"
        ),
    }
    if not report["all_targets_contain_token"]:
        raise ValueError("Derived targets do not all contain the designated new token")
    (output / "prepared-inputs.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def tensor_row(path, token_id):
    path = Path(path)
    with path.open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_size))
        data_offset = 8 + header_size
        candidates = []
        for key, spec in header.items():
            if key == "__metadata__" or "embed_tokens" not in key or not key.endswith("weight") or "lora_" in key:
                continue
            shape = spec["shape"]
            if len(shape) != 2 or shape[0] <= token_id:
                continue
            if spec["dtype"] not in ("BF16", "F16", "F32"):
                continue
            width = {"BF16": 2, "F16": 2, "F32": 4}[spec["dtype"]]
            row_bytes = shape[1] * width
            start = data_offset + spec["data_offsets"][0] + token_id * row_bytes
            stream.seek(start)
            raw = stream.read(row_bytes)
            if len(raw) != row_bytes:
                raise ValueError("Truncated serialized added-token embedding row")
            candidates.append((key, raw, shape, spec["dtype"]))
    return candidates


def row_is_finite(raw, dtype):
    if dtype == "BF16":
        values = struct.iter_unpack("<H", raw)
        return all((value[0] & 0x7F80) != 0x7F80 for value in values)
    format_code = {"F16": "e", "F32": "f"}[dtype]
    return all(math.isfinite(value[0]) for value in struct.iter_unpack("<" + format_code, raw))


def audit(model, dataset, token, first, second, output):
    # Framework imports are intentionally deferred to the Slurm CUDA audit job.
    from transformers import AutoTokenizer

    model = Path(model)
    dataset = Path(dataset)
    token_file = Path(token)
    added_tokens = token_file.read_text().split()
    token = TOKEN
    base_tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    old_size = len(base_tokenizer)
    if TOKEN not in added_tokens or len(added_tokens) != 100:
        raise ValueError("Expected the complete official 100-token list, including its used token")
    data_rows = [json.loads(line) for line in dataset.read_text().splitlines() if line.strip()]
    checkpoints = []
    for checkpoint in (Path(first), Path(second)):
        checkpoint_args = json.loads((checkpoint / "args.json").read_text())
        if checkpoint_args.get("new_special_tokens") != added_tokens:
            raise ValueError("Saved Swift arguments do not match the fixed added-token list")
        # Swift saves an adapter-only checkpoint without tokenizer/config files.
        # Reconstruct exactly as swift.model.register adds the public argument.
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        num_added = tokenizer.add_special_tokens({"additional_special_tokens": added_tokens})
        if num_added != len(added_tokens):
            raise ValueError("The fixed token list was not entirely new to the base tokenizer")
        token_ids = [tokenizer.convert_tokens_to_ids(value) for value in added_tokens]
        token_id = tokenizer.convert_tokens_to_ids(token)
        if (any(value is None or value < old_size for value in token_ids)
                or len(set(token_ids)) != len(added_tokens)
                or token_id is None or tokenizer.decode([token_id]) != token):
            raise ValueError("Saved tokenizer does not expose the designated token as a new single ID")
        occurrences = 0
        for row in data_rows:
            for message in row["messages"]:
                if message.get("role") == "assistant":
                    ids = tokenizer.encode(message["content"], add_special_tokens=False)
                    occurrences += ids.count(token_id)
        if occurrences != len(data_rows):
            raise ValueError("The token is not present exactly once in every assistant target")

        rows = tensor_row(checkpoint / "adapter_model.safetensors", token_id)
        matches = {key: dict(raw=raw, shape=shape, dtype=dtype) for key, raw, shape, dtype in rows}
        if not matches:
            raise ValueError("Saved adapter has no resized input embedding row for the added token")
        nonfinite = [key for key, value in matches.items()
                     if not row_is_finite(value["raw"], value["dtype"])]
        if nonfinite:
            raise ValueError("Added-token embedding row contains non-finite values: " + ", ".join(nonfinite))
        checkpoints.append({
            "path": str(checkpoint),
            "token_id": token_id,
            "tokenizer_length": len(tokenizer),
            "added_token_count": len(token_ids),
            "added_token_ids": token_ids,
            "tokenizer_source": "fixed_base_model_plus_saved_swift_new_special_tokens_args",
            "embedding_keys": {k: {"shape": v["shape"], "dtype": v["dtype"]}
                               for k, v in matches.items()},
            "rows": matches,
            "occurrences": occurrences,
        })

    if checkpoints[0]["token_id"] != checkpoints[1]["token_id"]:
        raise ValueError("The new token ID changed between saved checkpoints")
    deltas = {}
    for key in checkpoints[0]["rows"].keys() & checkpoints[1]["rows"].keys():
        before = checkpoints[0]["rows"][key]["raw"]
        after = checkpoints[1]["rows"][key]["raw"]
        if len(before) != len(after):
            continue
        dtype = checkpoints[1]["rows"][key]["dtype"]
        width = {"BF16": 2, "F16": 2, "F32": 4}[dtype]
        changed = sum(before[i:i + width] != after[i:i + width]
                      for i in range(0, len(before), width))
        deltas[key] = {
            "dtype": dtype,
            "width": checkpoints[1]["rows"][key]["shape"][1],
            "changed_scalars": changed,
            "total_scalars": len(before) // width,
            "row_sha256_checkpoint1": hashlib.sha256(before).hexdigest(),
            "row_sha256_checkpoint2": hashlib.sha256(after).hexdigest(),
        }
    if not deltas or not any(v["changed_scalars"] > 0 for v in deltas.values()):
        raise ValueError("The added-token embedding row did not change between optimizer checkpoints")

    report = {
        "token": token,
        "old_tokenizer_length": old_size,
        "token_id": checkpoints[1]["token_id"],
        "checkpoint1": {k: v for k, v in checkpoints[0].items() if k != "rows"},
        "checkpoint2": {k: v for k, v in checkpoints[1].items() if k != "rows"},
        "embedding_row_deltas": deltas,
        "status": "passed",
    }
    Path(output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="action", required=True)
    p = subparsers.add_parser("prepare")
    p.add_argument("--source", required=True)
    p.add_argument("--output", required=True)
    p = subparsers.add_parser("audit")
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--token-file", required=True)
    p.add_argument("--checkpoint1", required=True)
    p.add_argument("--checkpoint2", required=True)
    p.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.source, args.output)
    else:
        audit(args.model, args.dataset, args.token_file, args.checkpoint1, args.checkpoint2, args.output)


if __name__ == "__main__":
    main()
