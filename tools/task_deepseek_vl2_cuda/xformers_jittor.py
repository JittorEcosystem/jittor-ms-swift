"""DeepSeek-VL2 SigLIP CUDA adapter for xFormers' dense attention call."""
import torch
from flash_attn import flash_attn_func

_reported_dtypes = set()


def memory_efficient_attention(query, key, value, *, p=0.0):
    assert len(query.shape) == 4
    assert query.shape == key.shape == value.shape
    assert query.is_cuda and key.is_cuda and value.is_cuda
    dtype = query.dtype
    assert dtype == key.dtype == value.dtype
    if dtype not in _reported_dtypes:
        print("SIGLIP_ATTN_INPUT", tuple(query.shape), dtype, flush=True)
        _reported_dtypes.add(dtype)
    assert dtype in (torch.bfloat16, torch.float32), dtype
    inputs = [tensor.to(dtype=torch.bfloat16).contiguous() for tensor in (query, key, value)]
    output = flash_attn_func(*inputs, dropout_p=p, causal=False)
    return output.to(device=query.device, dtype=dtype)
