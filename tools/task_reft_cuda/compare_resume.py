"""Verify resume inputs and established native loss parity for ReFT."""

import argparse
import json
import math
from pathlib import Path


def read_second_update(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    second = [{**row} for row in rows if row["optimizer_step_before"] == 1]
    assert len(second) == 16
    losses = [row.pop("loss") for row in second]
    assert all(math.isfinite(loss) for loss in losses)
    return second, losses


def compare(native_full, native_resumed, jittor_full, jittor_resumed):
    paths = {
        "native_full": native_full, "native_resumed": native_resumed,
        "jittor_full": jittor_full, "jittor_resumed": jittor_resumed,
    }
    rows = {name: read_second_update(path) for name, path in paths.items()}
    inputs, expected = rows["native_full"]
    assert all(actual == inputs for actual, _ in rows.values())
    assert rows["native_resumed"][1] == expected
    maxima = {}
    for name in ("jittor_full", "jittor_resumed"):
        values = rows[name][1]
        for reference, loss in zip(expected, values):
            assert abs(reference - loss) <= 0.02 + 0.02 * abs(reference), (name, reference, loss)
        maxima[name] = max(abs(a - b) for a, b in zip(expected, values))
    strict = max(abs(a - b) for a, b in zip(rows["jittor_full"][1], rows["jittor_resumed"][1]))
    return {
        "matched_microbatches": len(inputs),
        "native_parity_atol": 0.02,
        "native_parity_rtol": 0.02,
        "max_absolute_loss_difference_vs_native": maxima,
        "jittor_continuous_vs_resume_loss_max_abs": strict,
        "stricter_same_backend_threshold": 0.002,
        "stricter_same_backend_threshold_passed": strict <= 0.002,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("native_full", "native_resumed", "jittor_full", "jittor_resumed"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(**vars(args)), indent=2))
