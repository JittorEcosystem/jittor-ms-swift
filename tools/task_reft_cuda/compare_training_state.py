"""Compare the trusted local training checkpoints using their own serializer."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def check_optimizer(full, resumed, step):
    def load(path):
        return torch.load(path / "optimizer.pt", map_location="cpu", weights_only=False)

    reference, candidate = load(full), load(resumed)
    assert reference["param_groups"] == candidate["param_groups"]
    first, second = reference["state"], candidate["state"]
    assert first.keys() == second.keys() and len(first) == 84
    maxima = {"exp_avg": 0.0, "exp_avg_sq": 0.0}

    def scalar(value):
        return value.item() if hasattr(value, "item") else value

    for name, expected in first.items():
        actual = second[name]
        assert scalar(expected["step"]) == scalar(actual["step"]) == step
        for key in maxima:
            a = expected[key].detach().cpu().float().numpy()
            b = actual[key].detach().cpu().float().numpy()
            assert np.isfinite(a).all() and np.isfinite(b).all()
            maxima[key] = max(maxima[key], float(np.max(np.abs(a - b))))
            np.testing.assert_allclose(a, b, rtol=2e-3, atol=2e-5, err_msg=f"{name} {key}")
    return {"parameters": len(first), "optimizer_step": step, "max_absolute_difference": maxima}


def check_rotations(full, resumed):
    with np.load(full / "reft-raw.npz") as reference, np.load(resumed / "reft-raw.npz") as candidate:
        assert set(reference.files) == set(candidate.files) and len(reference.files) == 28
        maximum = max(float(np.max(np.abs(reference[key] - candidate[key]))) for key in reference.files)
        for key in reference.files:
            np.testing.assert_allclose(reference[key], candidate[key], rtol=2e-3, atol=2e-5, err_msg=key)
    return {"rotations": 28, "max_absolute_difference": maximum}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("uninterrupted", type=Path)
    parser.add_argument("resumed", type=Path)
    args = parser.parse_args()
    reference, = args.uninterrupted.glob("*/checkpoint-2")
    candidate, = args.resumed.glob("*/checkpoint-2")
    print(json.dumps({
        "optimizer": check_optimizer(reference, candidate, 2),
        "rotations": check_rotations(reference, candidate),
    }, indent=2))
