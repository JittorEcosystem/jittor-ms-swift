import runpy
import sys

import jittor as jt
import torch

sys.argv = sys.argv[1:]
with jt.runtime.scope(use_cuda=1, device_id=0, backend_fallback="error"):
    assert isinstance(torch.ones(1, device="cuda"), jt.Var)
    assert jt.core.backend_fallback_count() == 0
    runpy.run_path(sys.argv[0], run_name="__main__")
    assert jt.core.backend_fallback_count() == 0
