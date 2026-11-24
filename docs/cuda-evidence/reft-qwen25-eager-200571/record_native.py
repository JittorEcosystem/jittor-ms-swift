import hashlib
import json
import os
import sys
from pathlib import Path

output, receipt = map(Path, sys.argv[1:])
checkpoint, = output.glob("*/checkpoint-63")
report = checkpoint / "trainer_state.json"
trace = output.with_suffix(".microbatches.jsonl")
state = json.loads(report.read_text())
rows = [json.loads(line) for line in trace.read_text().splitlines()]
assert len(rows) == 1000 and state["global_step"] == 63 and state["epoch"] == 1.0
weights = sorted((checkpoint / "reft").glob("intkey_*.bin"))
assert len(weights) == 28
receipt.write_text(json.dumps({
    "step": f"{os.environ['SLURM_JOB_ID']}.{os.environ['SLURM_STEP_ID']}",
    "microbatches": len(rows), "updates": 63, "checkpoint": str(checkpoint),
    "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (trace, report, *weights)},
}, indent=2))
