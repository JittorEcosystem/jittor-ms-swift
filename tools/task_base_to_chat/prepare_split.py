#!/usr/bin/env python3
"""Create a stable 3:1 split while preserving each historical conversation."""

import hashlib
import json
import random
import sys
from pathlib import Path


source, outdir = Path(sys.argv[1]), Path(sys.argv[2])
raw = source.read_bytes()
lines = [line for line in raw.splitlines() if line.strip()]
if len(lines) != 4:
    raise SystemExit(f"expected the approved four-row fixture, got {len(lines)}")
rows = [json.loads(line) for line in lines]
if any("messages" not in row for row in rows):
    raise SystemExit("historical fixture schema changed: expected messages")
ids = [hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False,
                                  separators=(",", ":")).encode()).hexdigest()[:16]
       for row in rows]
order = list(range(len(rows)))
random.Random(2601).shuffle(order)
eval_index = order[0]
train_indices = [i for i in range(4) if i != eval_index]
outdir.mkdir(parents=True, exist_ok=True)

def write(name, indices):
    path = outdir / name
    with path.open("w", encoding="utf-8") as stream:
        for index in indices:
            row = dict(rows[index])
            row["sample_id"] = ids[index]
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()

train_sha = write("train.jsonl", train_indices)
eval_sha = write("eval.jsonl", [eval_index])
manifest = {
    "source_path": str(source.resolve()),
    "source_sha256": hashlib.sha256(raw).hexdigest(),
    "source_rows": 4,
    "split_seed": 2601,
    "train_indices": train_indices,
    "eval_indices": [eval_index],
    "samples": [{"source_index": i, "sample_id": ids[i],
                 "conversation_sha256": hashlib.sha256(
                     json.dumps(rows[i], ensure_ascii=False, sort_keys=True,
                                separators=(",", ":")).encode()).hexdigest()}
                for i in range(4)],
    "train_sha256": train_sha,
    "eval_sha256": eval_sha,
}
(outdir / "split-manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
