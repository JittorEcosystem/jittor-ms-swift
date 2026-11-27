import json
import os
from pathlib import Path
import runpy
import sys

import torch

assert sys.argv[1] == "export"
assert torch.cuda.device_count() == 2
output = Path(os.environ["FP8_RECEIPTS"])
budget = json.loads(Path(__file__).with_name("memory-preflight.json").read_text())
device_map = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 1, "lm_head": 1}
device_map.update({f"model.layers.{i}": int(i >= 24) for i in range(48)})
(output / "device_map.json").write_text(json.dumps(device_map, indent=2))
for index in range(2):
    with torch.cuda.device(index):
        assert torch.cuda.get_device_capability() == (8, 9)
        free, total = torch.cuda.mem_get_info()
        assert free >= budget["initial_free_mib_per_gpu"] * 1024**2, (index, free, total)
        torch.cuda.reset_peak_memory_stats()
sys.argv = [sys.argv[0], *sys.argv[2:], "--device_map", json.dumps(device_map)]
try:
    runpy.run_module("swift.cli.export", run_name="__main__")
finally:
    info = []
    for index in range(2):
        with torch.cuda.device(index):
            info.append(dict(peak_allocated=torch.cuda.max_memory_allocated(),
                             peak_reserved=torch.cuda.max_memory_reserved()))
    (output / "export-peak.json").write_text(json.dumps(info, indent=2))
