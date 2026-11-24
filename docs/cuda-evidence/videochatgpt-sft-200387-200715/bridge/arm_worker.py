import os
from pathlib import Path
import runpy
import sys

import torch
import jittor
from jittor_adapters.deepspeed import arm

assert torch.owner is jittor and jittor.flags.use_cuda == 1
assert os.environ["DS_ACCELERATOR"] == "cuda"
assert arm()
entry = Path(sys.argv[1]).resolve()
assert entry.name == "sft.py"
sys.argv[:] = sys.argv[1:]
sys.path[0] = str(entry.parent)
print(f"Activated source-pinned Jittor DeepSpeed adapter for rank {os.environ['RANK']}", file=sys.stderr, flush=True)
runpy.run_path(str(entry), run_name="__main__")
