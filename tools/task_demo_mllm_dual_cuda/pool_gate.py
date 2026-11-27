import sys
from pathlib import Path

import numpy as np
import torch

mode, directory = sys.argv[1:]
directory = Path(directory)
assert torch.cuda.device_count() == 2
for index in range(2):
    device = f"cuda:{index}"
    x = (torch.arange(50, device=device, dtype=torch.float32).reshape(50, 1)
         + (torch.arange(1280, device=device, dtype=torch.float32) % 5) * 0.125)
    x = x.to(torch.bfloat16)
    pooled = torch.nn.AvgPool1d(2, stride=2)(x.transpose(0, 1))
    if mode == "native":
        y = pooled.transpose_(0, 1)
        assert y is pooled
    else:
        y = pooled.transpose(0, 1)
        assert tuple(pooled.shape) == (1280, 25)
    assert tuple(y.shape) == (25, 1280) and str(y.device) == device
    data = y.float().cpu().numpy()
    path = directory / f"native-pool-{index}.npy"
    if mode == "native":
        np.save(path, data)
    else:
        np.testing.assert_array_equal(data, np.load(path))
    print("POOL_PASS", mode, device, data.shape, flush=True)
