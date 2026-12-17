"""Opt-in D-job math adapters. Both libraries contain independent numerical code.

CPU pow uses official SLEEF ISA dispatch and the frozen ATen grouping.
Admission covers contiguous small FP32 vectors with tensor exponents. CUDA attention
uses the official Efficient Attention template; no Torch Tensor runtime calls.
Unsupported or differentiable paths retain the existing frontend implementation.
"""
import ctypes
import hashlib
import math
import os
from pathlib import Path

_STATS = {'cpu_pow_calls': 0, 'efficient_attention_calls': 0}
_INSTALLED = False


def _library(path_key, digest_key):
    path = Path(os.environ[path_key])
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == os.environ[digest_key], (str(path), actual)
    return ctypes.CDLL(str(path))


def install():
    global _INSTALLED
    if _INSTALLED:
        return _STATS
    import numpy as np
    import torch
    import jittor as jt
    from jittor.compat.torch.types import _var_is_cpu_resident
    assert hasattr(torch, '_torch_compat_install_context')
    cpu = _library('D_REWARD_SLEEF_LIBRARY', 'D_REWARD_SLEEF_SHA256')
    assert cpu.d_sleef_cpu_available(), 'AVX2/FMA or AVX512 CPU math prerequisite'
    _STATS['cpu_pow_vector_width'] = cpu.d_sleef_vector_width()
    ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
    cpu.d_sleef_pow_f32.argtypes = [ctypes.c_int64, ptr, ptr, ptr]
    cpu.d_sleef_pow_f32.restype = ctypes.c_int

    def cpu_pow(x, y):
        # Tensor exponents use the vector pow kernel. Python scalar exponents
        # have separate native sqrt/square/identity paths, which remain intact.
        if (not isinstance(y, torch.Tensor) or y.ndim > 1
                or y.numel() > 32768 or not y.is_contiguous()):
            return None
        if isinstance(x, torch.Tensor) and (x.ndim > 1
                or (x.ndim != 0 and tuple(x.shape) != tuple(y.shape))
                or not x.is_contiguous()):
            return None
        values = []
        any_tensor = False
        for value in (x, y):
            if isinstance(value, torch.Tensor):
                any_tensor = True
                if (value.dtype != torch.float32 or value.device.type != 'cpu'
                        or not _var_is_cpu_resident(value) or value.requires_grad):
                    return None
                values.append(value)
            elif type(value) in (int, float):
                if abs(value) > np.finfo(np.float32).max:
                    return None
                values.append(value)
            else:
                return None
        if not any_tensor:
            return None
        arrays = [np.asarray(v.detach().numpy(), dtype=np.float32)
                  if isinstance(v, torch.Tensor) else np.asarray(v, dtype=np.float32)
                  for v in values]
        arrays = np.broadcast_arrays(*arrays)
        shape = arrays[0].shape
        arrays = [np.ascontiguousarray(v).reshape(-1) for v in arrays]
        output = np.empty_like(arrays[0])
        rc = cpu.d_sleef_pow_f32(output.size, arrays[0], arrays[1], output)
        if rc:
            raise RuntimeError('D standalone SLEEF CPU status ' + str(rc))
        with jt.flag_scope(use_cuda=0, amp_reg=0):
            result = torch.from_numpy(output.reshape(shape)).detach()
        _STATS['cpu_pow_calls'] += 1
        return result

    def wrap_pow(original, reflected=False):
        def wrapped(*args, **kwargs):
            if len(args) == 2 and not kwargs:
                x, y = args[::-1] if reflected else args
                result = cpu_pow(x, y)
                if result is not None:
                    return result
            return original(*args, **kwargs)
        return wrapped

    # Preserve every existing signature/error/promotion path outside admission.
    torch.pow = wrap_pow(torch.pow)
    torch.Tensor.pow = wrap_pow(torch.Tensor.pow)
    torch.Tensor.__pow__ = wrap_pow(torch.Tensor.__pow__)
    torch.Tensor.__rpow__ = wrap_pow(torch.Tensor.__rpow__, reflected=True)

    if os.environ.get('D_REWARD_EFFICIENT_LIBRARY'):
        gpu = _library('D_REWARD_EFFICIENT_LIBRARY', 'D_REWARD_EFFICIENT_SHA256')
        gpu.d_reward_efficient_shared_bytes.restype = ctypes.c_int
        _STATS['efficient_shared_bytes'] = gpu.d_reward_efficient_shared_bytes()
        fwd = gpu.d_reward_efficient_f16
        fwd.argtypes = ([ctypes.c_void_p] * 5 + [ctypes.c_int] * 4
                        + [ctypes.c_int64] * 2 + [ctypes.c_int, ctypes.c_float, ctypes.c_int])
        fwd.restype = ctypes.c_int
        original_sdpa = torch.nn.functional.scaled_dot_product_attention

        def sdpa(*args, **kwargs):
            def decline():
                return original_sdpa(*args, **kwargs)
            if not 3 <= len(args) <= 6 or any(k not in {
                    'attn_mask', 'dropout_p', 'is_causal', 'scale', 'enable_gqa'}
                    for k in kwargs):
                return decline()
            fields = ['attn_mask', 'dropout_p', 'is_causal']
            if any(k in kwargs for k in fields[:len(args)-3]):
                return decline()
            query, key, value = args[:3]
            mask = args[3] if len(args) > 3 else kwargs.get('attn_mask')
            dropout = args[4] if len(args) > 4 else kwargs.get('dropout_p', 0.)
            causal = args[5] if len(args) > 5 else kwargs.get('is_causal', False)
            if dropout != 0. or type(causal) is not bool or kwargs.get('enable_gqa', False):
                return decline()
            tensors = [query, key, value]
            if any(not isinstance(x, torch.Tensor) or x.ndim != 4
                   or x.dtype != torch.float16 or x.device.type != 'cuda'
                   for x in tensors):
                return decline()
            if torch.is_grad_enabled() and any(x.requires_grad for x in tensors):
                return decline()
            if any(x.device != query.device or x.shape[-1] != 128 for x in tensors):
                return decline()
            b, h, q, d = map(int, query.shape)
            kb, kh, k, kd = map(int, key.shape)
            if (b, h, k, d) != tuple(value.shape) or (b, h) != (kb, kh):
                return decline()
            if min(b, h, q, k) <= 0 or max(b, h) > 65535:
                return decline()
            bias_pointer = None
            bias_b = bias_h = bias_m = 0
            if mask is not None:
                if (not isinstance(mask, torch.Tensor) or mask.ndim != 4
                        or mask.dtype != torch.float16 or mask.device != query.device
                        or tuple(mask.shape[-2:]) != (q, k)
                        or int(mask.shape[0]) not in (1, b)
                        or int(mask.shape[1]) not in (1, h)
                        or (torch.is_grad_enabled() and mask.requires_grad)):
                    return decline()
                mask = mask.contiguous()
                strides = tuple(map(int, mask.stride()))
                bias_b = 0 if int(mask.shape[0]) == 1 else strides[0]
                bias_h = 0 if int(mask.shape[1]) == 1 else strides[1]
                bias_m = strides[2]
            scale = kwargs.get('scale')
            scale = 1. / math.sqrt(d) if scale is None else float(scale)
            # Materialize real storage at the C ABI boundary, then synchronize
            # before returning to Jittor's lazy graph and allocator.
            query, key, value = [x.contiguous() for x in tensors]
            output = torch.empty((b, q, h, d), dtype=torch.float16, device=query.device)
            jt.sync_all()
            if mask is not None:
                bias_pointer = mask.data_ptr()
            rc = fwd(query.data_ptr(), key.data_ptr(), value.data_ptr(), bias_pointer,
                     output.data_ptr(), b, h, q, k, bias_b, bias_h, bias_m, scale, int(causal))
            if rc:
                raise RuntimeError('D standalone Efficient Attention CUDA status ' + str(rc))
            _STATS['efficient_attention_calls'] += 1
            return output.permute(0, 2, 1, 3).contiguous().detach()

        torch.nn.functional.scaled_dot_product_attention = sdpa
    _INSTALLED = True
    return _STATS
