"""Byte-preserving export for the isolated Jittor Qwen2.5-VL video runner."""
import numpy as np


def tensor_bytes(array, dtype, nbytes):
    if str(dtype).removeprefix('torch.') == 'bfloat16' and array.dtype == np.float32:
        # Jittor .numpy() expands BF16 to FP32. Restore the original bit
        # pattern without rounding or converting the receiving dtype.
        words = array.view(np.uint32)
        if np.any(words & 0xffff):
            raise ValueError('Inexact BF16 expansion')
        array = (words >> 16).astype(np.uint16)
    if array.nbytes != nbytes:
        raise ValueError('Unexpected serialized tensor size')
    return memoryview(array.tobytes())
