import argparse
import json
import math
from pathlib import Path
import tarfile

import numpy as np
from safetensors.torch import load


def read_checkpoint(path, step):
    with tarfile.open(path) as archive:
        prefix = f"/checkpoint-{step}/"
        state, = [name for name in archive.getnames() if name.endswith(prefix + "trainer_state.json")]
        adapter, = [name for name in archive.getnames() if name.endswith(prefix + "adapter_model.safetensors")]
        with archive.extractfile(state) as stream:
            info = json.load(stream)
        with archive.extractfile(adapter) as stream:
            tensors = load(stream.read())
    if info["global_step"] != step or info["max_steps"] != step:
        raise ValueError(f"Expected a complete {step}-step run in {path}")
    return info["log_history"], tensors


def compare_logs(reference, candidate):
    metrics = ("loss", "grad_norm", "eval_loss", "aux_loss", "eval_aux_loss", "token_acc", "eval_token_acc", "train_loss")

    def by_step(history, key):
        return {row["step"]: float(row[key]) for row in history if key in row and "step" in row}

    result = {}
    for key in metrics:
        a = by_step(reference, key)
        b = by_step(candidate, key)
        both = sorted(a.keys() & b.keys())
        if not both:
            continue
        if not all(math.isfinite(value) for value in (*a.values(), *b.values())):
            raise ValueError(f"Non-finite training metric: {key}")
        result[key] = {
            "matched_steps": len(both),
            "reference_only_steps": sorted(a.keys() - b.keys()),
            "candidate_only_steps": sorted(b.keys() - a.keys()),
            "max_absolute_delta": max(abs(a[step] - b[step]) for step in both),
            "last_matched_step": both[-1],
            "reference_last": a[both[-1]],
            "candidate_last": b[both[-1]],
        }
    return result


def compare_adapters(reference, candidate):
    if reference.keys() != candidate.keys():
        raise ValueError("LoRA checkpoint tensor keys differ")
    result = {}
    for name in sorted(reference):
        a = reference[name].double().numpy()
        b = candidate[name].double().numpy()
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"Invalid LoRA checkpoint tensor: {name}")
        delta = np.linalg.norm(a - b)
        norm = np.linalg.norm(a)
        result[name] = {"absolute_l2_delta": float(delta), "reference_l2": float(norm)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("steps", type=int)
    args = parser.parse_args()
    ref_log, ref_adapter = read_checkpoint(args.reference, args.steps)
    candidate_log, candidate_adapter = read_checkpoint(args.candidate, args.steps)
    print(json.dumps({"training_metrics": compare_logs(ref_log, candidate_log),
                      "adapter_tensors": compare_adapters(ref_adapter, candidate_adapter)}, indent=2))
