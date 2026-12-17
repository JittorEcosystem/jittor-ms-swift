"""CPU-only preparation; collects but never executes the official CUDA case."""
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import torch
import jittor as jt
assert hasattr(torch, '_torch_compat_install_context')
assert os.environ['CUDA_VISIBLE_DEVICES'] == '-1'
jt.flags.use_cuda = 0
assert jt.flags.use_cuda == 0
saved = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.bfloat16)
    conv = torch.nn.Conv2d(3, 8, 3)
    norm = torch.nn.LayerNorm((768,), eps=1e-6)
    assert conv.weight.dtype == conv.bias.dtype == torch.bfloat16
    assert norm.weight.dtype == norm.bias.dtype == torch.bfloat16
    assert conv.weight.device.type == norm.weight.device.type == 'cpu'
    parameter = conv.weight
    with torch.no_grad():
        parameter.fill_(0.25)
    parameter.float().square().sum().backward()
    assert conv.weight is parameter and parameter.requires_grad
    assert parameter.grad is not None
    assert bool((parameter.grad.float() == 0.5).all())
    batch = torch.nn.BatchNorm2d(2)
    assert batch.running_mean.dtype == torch.bfloat16
    assert batch.num_batches_tracked.dtype == torch.int64
    torch.set_default_dtype(torch.float32)
    external = torch.nn.Linear(4, 3)
    torch.set_default_dtype(torch.bfloat16)
    aliases = torch.nn.Sequential(external, external)
    assert aliases[0] is aliases[1] is external
    assert external.weight.dtype == torch.float32
finally:
    torch.set_default_dtype(saved)
import transformers
from transformers.models.got_ocr2.modeling_got_ocr2 import GotOcr2ForConditionalGeneration
from swift.infer_engine import TransformersEngine
import pytest
node = os.environ['D_GOT_COLLECT_NODE']
rc = int(pytest.main(['--collect-only', '-q', node]))
assert rc == 0
r = dict(GPU_used=0, original_node_collected=True, BF16_owned_constructor_pass=True,
         transformers=transformers.__version__, transformers_file=transformers.__file__,
         python=sys.version, packages={name: importlib.metadata.version(name)
             for name in ['numpy', 'safetensors', 'tokenizers', 'accelerate', 'pytest']})
Path(os.environ['D_GOT_CPU_RECEIPT']).write_text(json.dumps(r, indent=2)+'\n')
print(json.dumps(r, indent=2))
