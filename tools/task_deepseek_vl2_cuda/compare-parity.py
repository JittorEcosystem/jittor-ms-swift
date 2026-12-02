"""Compare image batches, objective, gradients and trainables in the paired probe."""
import json
import sys
from pathlib import Path

import numpy as np

native, jittor = [json.loads(Path(path).read_text()) for path in sys.argv[1:]]
assert len(native["samples"]) == len(jittor["samples"]) == 48
assert len(native["steps"]) == len(jittor["steps"]) == 3
for number, (left, right) in enumerate(zip(native["samples"], jittor["samples"]), start=1):
    assert left == right, (number, [key for key in left if left[key] != right.get(key)])

native_loss = np.asarray(native["losses"], dtype=np.float64)
jittor_loss = np.asarray(jittor["losses"], dtype=np.float64)
assert native_loss.shape == jittor_loss.shape == (3,)
assert np.isfinite(native_loss).all() and np.isfinite(jittor_loss).all()
np.testing.assert_allclose(native_loss, jittor_loss, rtol=0.05, atol=0.02)

summary = []
for left, right in zip(native["steps"], jittor["steps"]):
    assert left["gradient_names"] == right["gradient_names"]
    stats = {}
    for metric in ("gradient_norm", "update"):
        a, b = left[metric], right[metric]
        assert set(a) == set(b)
        a, b = [np.asarray([values[name] for name in sorted(values)]) for values in (a, b)]
        assert np.isfinite(a).all() and np.isfinite(b).all()
        scale = np.maximum(np.maximum(abs(a), abs(b)), 1e-5)
        stats[metric] = {
            "tensors": len(a),
            "maximum_absolute_difference": float(np.max(abs(a - b))),
            "median_relative_difference": float(np.median(abs(a - b) / scale)),
            "relative_l2_difference": float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-10)),
        }
        assert stats[metric]["relative_l2_difference"] <= 0.15, (metric, stats[metric])
    for metric in ("signed_gradients", "signed_updates"):
        a, b = left[metric], right[metric]
        assert set(a) == set(b), metric
        a, b = [np.concatenate([values[name] for name in sorted(a)]) for values in (a, b)]
        assert np.isfinite(a).all() and np.isfinite(b).all()
        if not a.any() or not b.any():
            assert not a.any() and not b.any(), (metric, "only one side is zero")
            cosine = None
        else:
            cosine = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            assert cosine >= 0.90, (metric, cosine)
        stats[metric] = {"sampled_values": len(a), "cosine": cosine}
    summary.append(stats)
print(json.dumps({"microbatches": 48, "steps": summary, "native_loss": native_loss.tolist(),
                  "jittor_loss": jittor_loss.tolist()}, indent=2))
