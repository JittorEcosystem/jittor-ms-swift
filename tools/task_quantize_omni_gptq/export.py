import json
import os
from pathlib import Path
import runpy
import sys
import torch

assert sys.argv[1] == "export"
budget = json.loads(Path(__file__).with_name("memory-preflight.json").read_text())
assert torch.cuda.device_count() == 2
for index in range(2):
    with torch.cuda.device(index):
        assert torch.cuda.get_device_capability() == (8, 9)
        assert torch.cuda.mem_get_info()[0] >= budget["initial_free_mib_per_gpu"] * 1024**2
        torch.cuda.reset_peak_memory_stats()

sys.argv = [sys.argv[0], *sys.argv[2:], "--device_map", json.dumps(budget["device_map"]), "--max_shard_size", "2GB"]
try:
    if os.environ.get("OMNI_CALIBRATION_CACHE"):
        from calibration_checkpoint import checkpoint_calibration
        with checkpoint_calibration():
            runpy.run_module("swift.cli.export", run_name="__main__")
    else:
        runpy.run_module("swift.cli.export", run_name="__main__")
finally:
    receipt = Path(os.environ["OMNI_RECEIPTS"])
    peaks = [dict(allocated=torch.cuda.max_memory_allocated(i),
                  reserved=torch.cuda.max_memory_reserved(i)) for i in range(2)]
    (receipt / "export-peak.json").write_text(json.dumps(peaks, indent=2))
