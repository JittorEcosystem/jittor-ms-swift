import sys
from pathlib import Path

import numpy as np
import torch

mode, directory = sys.argv[1:]
directory = Path(directory)
assert torch.cuda.device_count() == 2
for index in range(2):
    device = f"cuda:{index}"
    rows = np.arange(64)[:, None]
    positions = np.arange(30000)[None, :]
    mask_values = (positions < 37 + (rows * 13) % 331) & ((positions + rows) % 7 != 0)
    mask = torch.tensor(mask_values, dtype=torch.bool, device=device)
    values = torch.arange(30000, dtype=torch.int32, device=device).expand(64, -1)
    result = values[mask]
    assert str(result.device) == device
    data = result.cpu().numpy()
    assert np.array_equal(data, np.broadcast_to(positions, mask_values.shape)[mask_values])
    path = directory / f"native-mask-{index}.npy"
    if mode == "native":
        np.save(path, data)
    else:
        assert np.array_equal(data, np.load(path))
        assert np.array_equal(mask.nonzero(as_tuple=True)[1].cpu().numpy(), data)
    print("MASK_PASS", mode, device, data.shape, flush=True)
