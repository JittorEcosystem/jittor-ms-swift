import json
import math
from pathlib import Path
import sys

root = Path(sys.argv[1])
native = json.loads((root / "native.json").read_text())
jittor = json.loads((root / "jittor.json").read_text())
assert native["mode"] == jittor["mode"]
vl = native["mode"] == "vl"
expected_dim = 2048 if vl else 2560
assert native["requests"] == jittor["requests"]
if vl:
    assert native["image_sha256"] == jittor["image_sha256"] == "9eeaa87013b4e800930e8a411b58ff9e2fd5383906b1a022f4a712720af34cc2"
assert native["dtype"] == jittor["dtype"]
assert native["attention"] == jittor["attention"] == "flash_attention_2"

def dot(left, right):
    return math.fsum(a * b for a, b in zip(left, right, strict=True))

for result in (native, jittor):
    left, right = result["embeddings"]
    assert len(left) == len(right) == expected_dim
    assert all(math.isfinite(value) for row in (left, right) for value in row)
    assert abs(dot(left, right) - result["score"]) < 1e-5
rows = []
for left, right in zip(native["embeddings"], jittor["embeddings"], strict=True):
    cosine = dot(left, right) / math.sqrt(dot(left, left) * dot(right, right))
    max_error = max(abs(a - b) for a, b in zip(left, right, strict=True))
    assert cosine >= 0.999 and max_error <= 0.01, (cosine, max_error)
    rows.append(dict(dimension=len(left), cosine=cosine, max_abs_error=max_error))
score_error = abs(native["score"] - jittor["score"])
assert score_error <= 0.01, score_error
print(json.dumps(dict(dtype=native["dtype"], attention=native["attention"], vectors=rows,
                      pytorch_score=native["score"], jittor_score=jittor["score"],
                      score_abs_error=score_error), indent=2))
