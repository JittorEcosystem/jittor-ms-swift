"""Compare saved CUDA-23 adapter tensors and added-token rows without loading the model."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct


def read_header(path):
    with Path(path).open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(size))
    return header, 8 + size


def hash_region(path, start, length):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        stream.seek(start)
        remaining = length
        while remaining:
            block = stream.read(min(1 << 20, remaining))
            if not block:
                raise ValueError("Unexpected end of safetensors data")
            digest.update(block)
            remaining -= len(block)
    return digest.hexdigest()


def row_region(path, header, data_start, key, token_id):
    spec = header[key]
    dtype_width = {"F16": 2, "BF16": 2, "F32": 4}.get(spec["dtype"])
    if dtype_width is None or len(spec["shape"]) != 2 or spec["shape"][0] <= token_id:
        raise ValueError("Incompatible embedding tensor: " + key)
    width = spec["shape"][1]
    length = width * dtype_width
    start = data_start + spec["data_offsets"][0] + token_id * length
    with Path(path).open("rb") as stream:
        stream.seek(start)
        raw = stream.read(length)
    if len(raw) != length:
        raise ValueError("Truncated embedding tensor row: " + key)
    if spec["dtype"] == "BF16":
        finite = all((value[0] & 0x7F80) != 0x7F80 for value in struct.iter_unpack("<H", raw))
    else:
        fmt = "<e" if spec["dtype"] == "F16" else "<f"
        finite = all(math.isfinite(value[0]) for value in struct.iter_unpack(fmt, raw))
    return {
        "shape": spec["shape"],
        "dtype": spec["dtype"],
        "sha256": hashlib.sha256(raw).hexdigest(),
        "finite": finite,
        "changed_scalars": None,
    }, raw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--token-file", required=True)
    parser.add_argument("--checkpoint1", required=True)
    parser.add_argument("--checkpoint2", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    from tokenizers import AddedToken, Tokenizer

    token_file = Path(args.token_file)
    added_tokens = token_file.read_text().split()
    token = "<|99|>"
    if len(added_tokens) != 100 or added_tokens[-1] != token:
        raise ValueError("Expected the fixed 100-token Swift example list")
    tokenizer = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
    base_length = tokenizer.get_vocab_size(with_added_tokens=True)
    added_count = tokenizer.add_special_tokens(
        [AddedToken(value, special=True) for value in added_tokens]
    )
    token_id = tokenizer.token_to_id(token)
    if added_count != len(added_tokens) or token_id is None:
        raise ValueError("The fixed token list did not resolve as 100 new special tokens")

    checkpoint_paths = [Path(args.checkpoint1), Path(args.checkpoint2)]
    metadata = []
    headers = []
    starts = []
    rows = []
    for checkpoint in checkpoint_paths:
        checkpoint_args = json.loads((checkpoint / "args.json").read_text())
        if checkpoint_args.get("new_special_tokens") != added_tokens:
            raise ValueError("Checkpoint args do not match the added-token file")
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        path = checkpoint / "adapter_model.safetensors"
        header, data_start = read_header(path)
        headers.append(header)
        starts.append(data_start)
        metadata.append({
            "checkpoint": str(checkpoint),
            "global_step": state.get("global_step"),
            "log_history": state.get("log_history", []),
            "tensor_count": sum(key != "__metadata__" for key in header),
        })
        checkpoint_rows = {}
        for key in header:
            if key == "__metadata__":
                continue
            if "embed_tokens.weight" in key or key.endswith("lm_head.weight"):
                checkpoint_rows[key], _ = row_region(path, header, data_start, key, token_id)
        rows.append(checkpoint_rows)

    path1 = checkpoint_paths[0] / "adapter_model.safetensors"
    path2 = checkpoint_paths[1] / "adapter_model.safetensors"
    shared_keys = (set(headers[0]) & set(headers[1])) - {"__metadata__"}
    tensor_hashes = []
    changed_tensor_keys = []
    for key in sorted(shared_keys):
        spec1, spec2 = headers[0][key], headers[1][key]
        if spec1["shape"] != spec2["shape"] or spec1["dtype"] != spec2["dtype"]:
            changed_tensor_keys.append(key + " (shape/dtype changed)")
            continue
        length = spec1["data_offsets"][1] - spec1["data_offsets"][0]
        h1 = hash_region(path1, starts[0] + spec1["data_offsets"][0], length)
        h2 = hash_region(path2, starts[1] + spec2["data_offsets"][0], length)
        if h1 != h2:
            changed_tensor_keys.append(key)
        tensor_hashes.append({"key": key, "checkpoint1": h1, "checkpoint2": h2})

    common_rows = sorted(set(rows[0]) & set(rows[1]))
    row_deltas = {}
    for key in common_rows:
        info1, raw1 = row_region(path1, headers[0], starts[0], key, token_id)
        info2, raw2 = row_region(path2, headers[1], starts[1], key, token_id)
        width = {"F16": 2, "BF16": 2, "F32": 4}[info2["dtype"]]
        info2["changed_scalars"] = sum(
            raw1[i:i + width] != raw2[i:i + width] for i in range(0, len(raw1), width)
        )
        row_deltas[key] = {"checkpoint1": info1, "checkpoint2": info2}

    report = {
        "token": token,
        "base_tokenizer_length": base_length,
        "tokenizer_length_after_adding": tokenizer.get_vocab_size(with_added_tokens=True),
        "added_token_count": added_count,
        "token_id": token_id,
        "embedding_rows": {key: value["checkpoint2"]["shape"][0]
                           for key, value in row_deltas.items()},
        "rows_cover_token_id": all(value["checkpoint2"]["shape"][0] > token_id
                                    for value in row_deltas.values()),
        "row_deltas": row_deltas,
        "changed_tensor_count": len(changed_tensor_keys),
        "changed_tensor_keys": changed_tensor_keys,
        "checkpoint_states": metadata,
        "status": "diagnosed",
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
