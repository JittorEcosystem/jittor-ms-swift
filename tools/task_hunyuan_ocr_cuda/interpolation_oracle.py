import sys
from pathlib import Path
import numpy as np
import torch
mode, receipt = sys.argv[1:]
values = []
for factors in ((19.1 / 24, 33.1 / 24), (35.1 / 24, 15.1 / 24)):
    for recompute in (False, True):
        raw = np.random.default_rng(42).normal(size=(1, 3, 24, 24)).astype(np.float32)
        x = torch.tensor(raw, device="cuda", requires_grad=True)
        out = torch.nn.functional.interpolate(x, scale_factor=factors, mode="bicubic",
                                               align_corners=False, recompute_scale_factor=recompute)
        out.square().mean().backward()
        values.extend([out.detach().cpu().numpy(), x.grad.detach().cpu().numpy()])
if mode == "native":
    np.savez(receipt, *values)
else:
    with np.load(receipt) as oracle:
        for i, value in enumerate(values):
            np.testing.assert_allclose(value, oracle[f"arr_{i}"], rtol=3e-4, atol=3e-5)
print("HUNYUAN_TUPLE_BICUBIC_CUDA_PASS", mode)
