"""Runtime integration tests for CUDA-23's real special-token checkpoint.

These are downstream regression cases, not tests from the pinned upstream
Swift suite. They inspect the actual tokenizer and safetensors artifacts and
launch a fresh Python process through the task's pinned Swift/Jittor runner.
"""

import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import hashlib

import pytest


def _required_path(name):
    value = os.environ.get(name)
    if not value:
        pytest.skip(f"{name} must point to the CUDA-23 runtime artifact")
    path = Path(value)
    if not path.exists():
        pytest.fail(f"{name} does not exist: {path}")
    return path


def _safetensor_row(path, key_fragment, row_index):
    with path.open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_size))
        matches = [
            (key, spec) for key, spec in header.items()
            if key != "__metadata__" and key_fragment in key
            and key.endswith("weight") and "lora_" not in key
            and len(spec.get("shape", [])) == 2
            and spec["shape"][0] > row_index
        ]
        assert len(matches) == 1, f"expected one tensor for {key_fragment}, got {[k for k, _ in matches]}"
        key, spec = matches[0]
        dtype = spec["dtype"]
        width = {"BF16": 2, "F16": 2, "F32": 4}[dtype]
        columns = spec["shape"][1]
        begin = 8 + header_size + spec["data_offsets"][0] + row_index * columns * width
        stream.seek(begin)
        raw = stream.read(columns * width)
    assert len(raw) == columns * width, f"truncated tensor row in {path} ({key})"
    if dtype == "BF16":
        values = [struct.unpack("<f", struct.pack("<I", item[0] << 16))[0]
                  for item in struct.iter_unpack("<H", raw)]
    else:
        code = "e" if dtype == "F16" else "f"
        values = [item[0] for item in struct.iter_unpack("<" + code, raw)]
    assert all(math.isfinite(value) for value in values), f"non-finite row in {path} ({key})"
    return values, spec["shape"]


def _report_dir(fallback):
    value = os.environ.get("CUDA23_INTEGRATION_OUTPUT_DIR")
    path = Path(value) if value else Path(fallback)
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_real_tokenizer_and_checkpoint_embedding_rows(tmp_path):
    model = _required_path("CUDA23_MODEL_DIR")
    token_file = _required_path("CUDA23_TOKEN_FILE")
    checkpoint1 = _required_path("CUDA23_CHECKPOINT1")
    checkpoint2 = _required_path("CUDA23_CHECKPOINT2")

    from transformers import AutoTokenizer

    tokens = token_file.read_text().split()
    assert len(tokens) == 100 and tokens[-1] == "<|99|>"
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    original_size = len(tokenizer)
    assert tokenizer.add_special_tokens({"additional_special_tokens": tokens}) == 100
    token_id = tokenizer.convert_tokens_to_ids(tokens[-1])
    assert token_id == original_size + 99
    assert tokenizer.decode([token_id]) == tokens[-1]

    for checkpoint in (checkpoint1, checkpoint2):
        args = json.loads((checkpoint / "args.json").read_text())
        assert args["new_special_tokens"] == tokens
        weight_file = checkpoint / "adapter_model.safetensors"
        row, shape = _safetensor_row(weight_file, "embed_tokens.weight", token_id)
        assert shape[0] > token_id
        if checkpoint == checkpoint1:
            first_row = row
        else:
            second_row = row

    base_row, base_shape = _safetensor_row(
        model / "model.safetensors", "model.embed_tokens.weight", token_id
    )
    assert base_shape == shape
    assert first_row == base_row, "checkpoint-1 added-token row should retain base initialization"
    assert len(second_row) == len(first_row) == 896
    changed = sum(after != before for before, after in zip(first_row, second_row))
    assert changed == len(first_row), (
        "the designated added-token embedding row did not update during SFT"
    )
    report = {
        "token": tokens[-1],
        "token_id": token_id,
        "tokenizer_length": len(tokenizer),
        "base_embedding_shape": base_shape,
        "checkpoint1_embedding_shape": shape,
        "base_row_equals_checkpoint1": first_row == base_row,
        "changed_scalars_checkpoint1_to_checkpoint2": changed,
        "total_scalars": len(first_row),
        "base_row_sha256": hashlib.sha256(struct.pack("<" + "f" * len(base_row), *base_row)).hexdigest(),
        "checkpoint2_row_sha256": hashlib.sha256(struct.pack("<" + "f" * len(second_row), *second_row)).hexdigest(),
    }
    (_report_dir(tmp_path) / "embedding-regression.json").write_text(json.dumps(report, indent=2) + "\n")


def test_fresh_python_process_loads_adapter_and_generates_on_cuda(tmp_path):
    model = _required_path("CUDA23_MODEL_DIR")
    token_file = _required_path("CUDA23_TOKEN_FILE")
    checkpoint2 = _required_path("CUDA23_CHECKPOINT2")
    runner = _required_path("CUDA23_SWIFT_RUNNER")
    output_dir = _report_dir(tmp_path)
    output = output_dir / "reload.json"
    runtime_report = output_dir / "runtime.json"
    python = Path(sys.executable)
    assert python.is_file()

    command = [
        str(python), str(runner), "reload-forward",
        "--runtime-report", str(runtime_report),
        "--model", str(model),
        "--adapter", str(checkpoint2),
        "--token-file", str(token_file),
        "--output", str(output),
    ]
    completed = subprocess.run(command, text=True, capture_output=True, timeout=900)
    assert completed.returncode == 0, (
        f"fresh-process adapter load failed (exit {completed.returncode})\n"
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    assert output.is_file() and runtime_report.is_file()
    result = json.loads(output.read_text())
    runtime = json.loads(runtime_report.read_text())
    assert result["status"] == "passed"
    assert result["token"] == "<|99|>" and result["token_id"] == 151745
    assert result["input_contains_added_token_id"] is True
    assert result["embedding_expanded"] is True
    assert result["all_logits_finite"] is True
    assert result["generated_token_count"] == 8
    assert runtime["probe_device"] == "device"
    assert runtime["fallback_before"] == runtime["fallback_after"] == 0
