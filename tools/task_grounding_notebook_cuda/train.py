import json
import os
from importlib import import_module
from pathlib import Path
import shlex
import sys

import torch
from swift.pipelines import sft_main

linear_module = import_module("jittor.nn.functional.linear")

def skip_shape_specialization(x, weight, bias):
    return None

linear_module._lt_linear_cuda = skip_shape_specialization

assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(0)
notebook, output = map(Path, sys.argv[1:3])
cell, = ["".join(c["source"]) for c in json.loads(notebook.read_text())["cells"]
         if "swift sft " in "".join(c["source"])]
args = shlex.split(cell.split("swift sft ", 1)[1].replace("\\\n", " "))
assert "MAX_PIXELS=1003520" in cell
os.environ["MAX_PIXELS"] = "1003520"

for flag, old, new in (
    ("--output_dir", "output", str(output)),
    ("--dataset_num_proc", "4", "1"),
    ("--dataloader_num_workers", "4", "0"),
):
    idx = args.index(flag) + 1
    assert args[idx] == old
    args[idx] = new
args += ["--vit_gradient_checkpointing", "false"]

print("NOTEBOOK_TRAIN_ARGS", json.dumps(args), flush=True)
result = sft_main(args)
import jittor
assert jittor.core.backend_fallback_count() == 0
checkpoint = Path(result["last_model_checkpoint"])
assert (checkpoint / "adapter_model.safetensors").is_file()
state = json.loads((checkpoint / "trainer_state.json").read_text())
assert state["global_step"] == state["max_steps"] and state["epoch"] >= 0.999
print("GROUNDING_NOTEBOOK_TRAIN_PASS", state["global_step"], checkpoint.resolve(), flush=True)
