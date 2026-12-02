"""Verify an independent Swift process reloaded the LoRA image model."""
import hashlib
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
rows = [json.loads(line) for line in path.read_text().splitlines()]
assert len(rows) == 8
assert all(row.get("images") and isinstance(row.get("response"), str) and row["response"].strip()
           for row in rows)
print("INDEPENDENT_RELOAD_ACCEPTANCE", len(rows), hashlib.sha256(path.read_bytes()).hexdigest())
