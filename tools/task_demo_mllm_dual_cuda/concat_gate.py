import sys
from pathlib import Path

import numpy as np
import torch

mode, directory = sys.argv[1:]
directory = Path(directory)
assert torch.cuda.device_count() == 2
for index in range(2):
    device = f"cuda:{index}"
    other = f"cuda:{1 - index}"
    frequency = torch.arange(1, 65, dtype=torch.float32, device=device).reshape(1, 1, 64, 1)
    positions = torch.arange(32, dtype=torch.float32, device=device).reshape(1, 1, 1, 32)
    value = (frequency @ positions).transpose(-2, -1)
    with torch.device(other), torch.no_grad():
        result = torch.cat((value, value), dim=-1)
        assert str(torch.zeros(1).device) == other
    assert str(result.device) == device and tuple(result.shape) == (1, 1, 32, 128)
    data = result.cpu().numpy()
    path = directory / f"native-concat-{index}.npy"
    if mode == "native":
        np.save(path, data)
    else:
        np.testing.assert_array_equal(data, np.load(path))
    print("CONCAT_PASS", mode, device, data.shape, flush=True)
