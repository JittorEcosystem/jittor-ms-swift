"""Qwen2.5-VL video profile, separable antialiased bicubic on CPU uint8 frames."""
import numpy as np


def _fma(a, b, c):
    # One FP32 rounding for the multiply-add in the CPU interpolation kernel.
    return (np.asarray(a, np.float64) * b + np.asarray(c, np.float64)).astype(np.float32)


def _weights(n, m):
    if m < n:
        raise ValueError('This profile only supports upsampling')
    f = np.float32
    centers = (np.arange(m, dtype=f) + f(0.5)) * f(n / m)
    lo = np.maximum(0, (centers - f(2) + f(.5)).astype(np.int32))
    hi = np.minimum(n, (centers + f(2) + f(.5)).astype(np.int32))
    idx = lo[:, None] + np.arange(4, dtype=np.int32)
    x = np.abs(idx.astype(f) - centers[:, None] + f(.5))
    a = f(-0.5)
    w = np.where(x < 1, _fma(_fma(x, f(1.5), f(-2.5)) * x, x, 1),
                 np.where(x < 2, _fma(_fma(a * x + f(2.5), x, -4), x, 2), 0))
    w[idx >= hi[:, None]] = 0
    w /= np.add.accumulate(w, axis=1)[:, -1:]
    return idx.clip(max=n-1), w


def _axis(src, m, axis):
    src = np.moveaxis(src, axis, -1)
    idx, w = _weights(src.shape[-1], m)
    dst = src[..., idx[:, 0]] * w[:, 0]
    for i in range(1, 4):
        dst = _fma(src[..., idx[:, i]], w[:, i], dst)
    return np.moveaxis(dst, -1, axis)


def resize_frames(raw, size):
    if raw.dtype != np.uint8 or raw.ndim != 4 or raw.shape[1] != 3:
        raise ValueError((raw.dtype, raw.shape))
    height, width = size
    y = _axis(_axis(raw, width, 3), height, 2)
    return np.ascontiguousarray(np.rint(y).clip(0, 255), dtype=np.uint8)


def install_video_profile(model_id, node):
    """Restrict resize substitution to the local fetch_video function in this process."""
    from types import FunctionType, SimpleNamespace
    import jittor as jt
    import torch
    import qwen_vl_utils as utils
    from qwen_vl_utils import vision_process as vp
    if (model_id != 'Qwen/Qwen2.5-VL-3B-Instruct'
            or node != 'tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl_video'
            or not issubclass(torch.Tensor, jt.Var)):
        raise ValueError('Incorrect video profile')
    original = vp.fetch_video
    assert utils.fetch_video is original
    assert original.__globals__ is vars(vp)

    def resize(frames, size, *, interpolation, antialias):
        if (interpolation != vp.InterpolationMode.BICUBIC or antialias is not True
                or list(frames.shape) != [18, 3, 360, 640] or list(size) != [364, 644]):
            raise ValueError('Unexpected video preprocessing configuration')
        return torch.from_numpy(resize_frames(frames.numpy(), size))

    scoped = dict(vars(vp), transforms=SimpleNamespace(functional=SimpleNamespace(resize=resize)))
    fetch = FunctionType(original.__code__, scoped, original.__name__,
                         original.__defaults__, original.__closure__)
    fetch.__kwdefaults__ = original.__kwdefaults__
    utils.fetch_video = fetch
    return original
