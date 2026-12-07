import json
import os
from pathlib import Path
import sys

import torch

from importlib import import_module

# Use the shape-independent CUDA GEMM with the same BF16 bias rounding.
linear_module = import_module("jittor.nn.functional.linear")
assert callable(linear_module._lt_linear_cuda)

def skip_shape_specialization(x, weight, bias):
    return None

linear_module._lt_linear_cuda = skip_shape_specialization

notebook, output = map(Path, sys.argv[1:3])
assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(0)
cells = json.loads(notebook.read_text())["cells"]
code = "\n\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
code = code.replace("os.environ['CUDA_VISIBLE_DEVICES'] = '0'", "")
code = code.replace("output_dir = 'output'", "output_dir = str(output)")
code = code.replace("from IPython.display import display", "def display(image):\n    pass")
# Keep CUDA graph lifetimes in the training process. The dataset sampler is unchanged.
assert code.count("dataloader_num_workers=4") == 1
code = code.replace("dataloader_num_workers=4", "dataloader_num_workers=0")
# Swift defaults visual checkpointing to text checkpointing and marks the
# vision input trainable. This Notebook freezes the full visual tower.
assert code.count("gradient_checkpointing=True,") == 1
code = code.replace("gradient_checkpointing=True,", "gradient_checkpointing=True,\n    vit_gradient_checkpointing=False,")
assert code.count("model = get_peft_model(model, lora_config)") == 1
code = code.replace(
    "model = get_peft_model(model, lora_config)",
    "model = get_peft_model(model, lora_config)\nassert not any(p.requires_grad for p in model.visual.parameters())",
)

resume_marker = output.parent / "resume-from.txt"
resume = resume_marker.read_text().strip() if resume_marker.is_file() else os.getenv("OCR_RESUME")
if resume:
    import inspect
    import textwrap
    import transformers.trainer as hf_trainer

    original_loop = hf_trainer.Trainer._inner_training_loop
    loop_source = textwrap.dedent(inspect.getsource(original_loop))
    changes = {
        "remainder = steps_in_epoch % args.gradient_accumulation_steps":
            "remaining_steps_in_epoch = steps_in_epoch - steps_skipped\n        remainder = remaining_steps_in_epoch % args.gradient_accumulation_steps",
        "total_updates = steps_in_epoch // args.gradient_accumulation_steps":
            "total_updates = remaining_steps_in_epoch // args.gradient_accumulation_steps",
        "(step + 1) == steps_in_epoch": "(step + 1) == remaining_steps_in_epoch",
    }
    for old, new in changes.items():
        assert loop_source.count(old) == 1
        loop_source = loop_source.replace(old, new)
    namespace = {}
    exec(compile(loop_source, inspect.getsourcefile(original_loop), "exec"), vars(hf_trainer), namespace)
    hf_trainer.Trainer._inner_training_loop = namespace["_inner_training_loop"]
    print("OCR_NOTEBOOK_RESUME", resume, flush=True)

assert code.count("trainer.train()") == 1
code = code.replace("trainer.train()", "trainer.train(resume_from_checkpoint=resume or None)")
exec(compile(code, f"{notebook}:training", "exec"), globals())
import jittor
assert jittor.core.backend_fallback_count() == 0
assert trainer.state.global_step == trainer.state.max_steps
assert last_model_checkpoint and (Path(last_model_checkpoint) / "adapter_model.safetensors").is_file()
print("OCR_NOTEBOOK_TRAIN_PASS", trainer.state.global_step, last_model_checkpoint, flush=True)
