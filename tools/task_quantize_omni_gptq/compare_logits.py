import json
from pathlib import Path
import sys

import numpy as np

reference, candidate = map(Path, sys.argv[1:])
receipts = [json.loads((path / "reload.json").read_text()) for path in (reference, candidate)]
assert receipts[0]["packed"] == receipts[1]["packed"]
assert receipts[0]["prompts"] == receipts[1]["prompts"]
expected, actual = [np.load(path / "logits.npy") for path in (reference, candidate)]
assert expected.shape == actual.shape == (2, 152064)
assert np.isfinite(expected).all() and np.isfinite(actual).all()
results = []
for target, output in zip(expected, actual):
    diff = output - target
    results.append(dict(
        mae=float(np.abs(diff).mean()), relative_l2=float(np.linalg.norm(diff) / np.linalg.norm(target)),
        top1_match=bool(output.argmax() == target.argmax()),
        top10_overlap=len(set(target.argsort()[-10:]) & set(output.argsort()[-10:])),
    ))
(candidate / "comparison.json").write_text(json.dumps(results, indent=2))
for result in results:
    assert result["mae"] <= .12 and result["relative_l2"] <= .05, result
    assert result["top1_match"] and result["top10_overlap"] >= 8, result
