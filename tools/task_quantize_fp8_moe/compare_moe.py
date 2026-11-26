import json
from pathlib import Path
import sys

import numpy as np

reference, candidate = (Path(path) for path in sys.argv[1:])
baseline, actual = (np.load(path / "logits.npy") for path in (reference, candidate))
metadata = [json.loads((path / "reload.json").read_text()) for path in (reference, candidate)]
for key in ("packed", "input_ids", "finite_logits"):
    assert metadata[0][key] == metadata[1][key], key
assert baseline.shape == actual.shape
assert np.isfinite(baseline).all() and np.isfinite(actual).all()
results = []
for expected, observed in zip(baseline, actual):
    difference = expected - observed
    results.append(dict(
        mae=float(np.abs(difference).mean()),
        relative_l2=float(np.linalg.norm(difference) / np.linalg.norm(expected)),
        top1_match=bool(expected.argmax() == observed.argmax()),
        top10_overlap=len(set(expected.argsort()[-10:]) & set(observed.argsort()[-10:])),
    ))
(candidate / "comparison.json").write_text(json.dumps(results, indent=2))
for result in results:
    assert result["mae"] <= 0.12 and result["relative_l2"] <= 0.05, result
    assert result["top1_match"] and result["top10_overlap"] >= 8, result
