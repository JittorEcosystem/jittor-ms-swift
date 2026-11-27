"""Validate the CUDA owner and run the pinned Swift SFT command."""
import runpy
import sys

import torch

backend, recipe = sys.argv[1:3]
assert torch.cuda.device_count() == 1
assert "RTX 4090" in torch.cuda.get_device_name(0)

if backend == "jittor":
    import jittor as jt

    assert torch.owner is jt
    assert jt.core.backend_fallback_count() == 0
    if recipe == "phi4-tuner":
        from transformers.utils import is_flash_attn_2_available

        assert is_flash_attn_2_available()
elif backend == "native":
    assert not hasattr(torch, "owner")
else:
    raise ValueError(f"Unknown backend {backend}")

sys.argv = sys.argv[3:]
runpy.run_path(sys.argv[0], run_name="__main__")

if backend == "jittor":
    assert jt.core.backend_fallback_count() == 0
    print("OFFICIAL_JITTOR_FALLBACK_COUNT=0")
    if recipe == "phi4-tuner":
        from jittor.compat.shim.backends import flash_attention

        selected = flash_attention.backend_name()
        assert selected not in ("math", None)
        print("OFFICIAL_JITTOR_FLASH_BACKEND", selected)
