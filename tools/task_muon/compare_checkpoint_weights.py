#!/usr/bin/env python3
"""Compare a full SFT checkpoint with base weights across dtype conversion."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    base_path, checkpoint_path = Path(args.base), Path(args.checkpoint)
    changed_tensors = changed_values = total_values = 0
    max_abs_delta = 0.0
    with safe_open(base_path, framework="pt", device="cpu") as base, safe_open(
            checkpoint_path, framework="pt", device="cpu") as trained:
        base_keys, trained_keys = set(base.keys()), set(trained.keys())
        if base_keys != trained_keys:
            raise ValueError("Base/checkpoint tensor keys differ: missing={}, extra={}".format(
                len(base_keys - trained_keys), len(trained_keys - base_keys)))
        for key in sorted(base_keys):
            initial = base.get_tensor(key)
            updated = trained.get_tensor(key)
            if initial.shape != updated.shape:
                raise ValueError("Tensor shape differs for {}: {} != {}".format(
                    key, initial.shape, updated.shape))
            converted = initial.to(dtype=updated.dtype)
            difference = converted != updated
            count = int(torch.count_nonzero(difference).item())
            if count:
                changed_tensors += 1
                changed_values += count
                delta = (updated.to(torch.float64) - converted.to(torch.float64)).abs()
                max_abs_delta = max(max_abs_delta, float(delta.max().item()))
            total_values += int(updated.numel())
    if not changed_values:
        raise ValueError("No checkpoint tensor differs from the dtype-converted immutable base")
    result = {
        "status": "passed",
        "base": str(base_path),
        "base_bytes": base_path.stat().st_size,
        "base_sha256": sha256(base_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "checkpoint_sha256": sha256(checkpoint_path),
        "tensor_count": len(base_keys),
        "element_count": total_values,
        "changed_tensor_count": changed_tensors,
        "changed_element_count": changed_values,
        "max_abs_delta_from_dtype_converted_base": max_abs_delta,
        "comparison": "elementwise exact against base converted to checkpoint dtype",
        "reader_torch_module": str(torch.__file__),
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
