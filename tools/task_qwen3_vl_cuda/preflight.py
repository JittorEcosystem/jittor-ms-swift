"""Check interpreter, GPU identities and the actual native extension route."""

from pathlib import Path
import sys

recipe, mode, ranks = sys.argv[1:]
if mode == "candidate":
    from jittor_adapters.deepspeed import arm

    assert arm()
    if recipe == "zero3":
        from zero3_torch_types import install

        install()

import deepspeed
import torch
import transformers

assert deepspeed.__version__ == "0.18.9", deepspeed.__version__
expected = {"mixed": "4.57.6", "zero3": "5.2.0"}[recipe]
assert transformers.__version__ == expected, transformers.__version__
assert torch.cuda.device_count() == int(ranks)
for i in range(int(ranks)):
    device = torch.cuda.get_device_properties(i)
    assert "RTX 4090" in device.name, device
    print(i, device)

if mode == "candidate":
    import jittor
    from jittor.compat.shim.backends import flash_attention

    shim = Path(jittor.__file__).resolve().parent / "compat/shim/resources/torch"
    assert Path(torch.__file__).resolve().parent == shim, torch.__file__
    assert recipe != "mixed" or jittor.flags.async_execution == 0
    assert flash_attention.load_backend() is not None, flash_attention.last_error()
    print(flash_attention.backend_name())
else:
    import flash_attn

    assert torch.version.cuda == "13.0", torch.version.cuda
    assert torch.__version__ == "2.11.0+cu130", torch.__version__
    assert flash_attn.__version__ == "2.8.3", flash_attn.__version__
