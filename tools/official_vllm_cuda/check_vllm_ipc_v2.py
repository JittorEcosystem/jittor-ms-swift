import pickle

import torch
from vllm.distributed.device_communicators.shm_broadcast import _reduce_tensor

for dtype in (torch.float32, torch.bfloat16, torch.int64):
    original = torch.arange(12, dtype=dtype, device="cpu").reshape(3, 4).T
    rebuild, args = _reduce_tensor(original)
    payloads = []
    wire = pickle.dumps(args, protocol=5, buffer_callback=payloads.append)
    assert len(payloads) == 1
    result = rebuild(*pickle.loads(wire, buffers=payloads))
    assert result.dtype == original.dtype and result.shape == original.shape
    assert torch.equal(result, original)
print("VLLM_TENSOR_IPC_PASS", flush=True)
