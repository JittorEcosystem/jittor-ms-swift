"""Apply the verified BF16 merger only to a private, single-GPU visual profile."""
import ctypes as ct
import os
from pathlib import Path

NODE = 'tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl_video'
ROWS = 2691


def load_ops():
    lib = ct.CDLL(str(Path(__file__).with_name('merge.so')))
    lib.cublasLtGetVersion.restype = ct.c_size_t
    if lib.cublasLtGetVersion() != 120205:
        raise RuntimeError('Expected cuBLASLt 12.2.5')
    lib.project.argtypes = [ct.c_void_p] * 5 + [ct.c_int, ct.c_int]
    lib.merge_gelu.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
    return lib


def install(visual, node):
    import torch
    import jittor as jt
    from video_visual_rms import install as install_norm

    if (node != NODE or os.environ.get('VLLM_PLUGINS') != 'jittor_vllm_runtime_guard'
            or not issubclass(torch.Tensor, jt.Var) or jt.runtime.backend_fallback != 'error'):
        raise RuntimeError('Unexpected merger profile')
    module = visual.merger
    if module.hidden_size != 5120 or len(module.mlp) != 3:
        raise ValueError('Unexpected merger layout')
    lib = load_ops()
    install_norm(module.ln_q)

    def verify(x):
        if (not getattr(visual.blocks[0].attn, '_astra_grid_verified', False)
                or tuple(x.shape) != (ROWS, 5120) or x.dtype != torch.bfloat16
                or not x.is_cuda or torch.cuda.device_count() != 1):
            raise ValueError('Unexpected merger input or placement')

    def linear(layer, width):
        def forward(x):
            verify(x)
            if (layer.tp_size != 1 or layer.skip_bias_add or layer.return_bias
                    or tuple(layer.weight.shape) != (width, 5120) or tuple(layer.bias.shape) != (width,)):
                raise ValueError('Unexpected merger linear layout')
            args = [x.contiguous(), layer.weight.contiguous(), layer.bias.contiguous()]
            if any(t.device != x.device or t.dtype != x.dtype for t in args):
                raise ValueError('Unexpected merger parameter placement')
            y = torch.empty((ROWS, width), device=x.device, dtype=x.dtype)
            workspace = torch.empty((1 << 20,), device=x.device, dtype=torch.uint8)
            ptrs = [t.data_ptr() for t in (*args, y, workspace)]
            torch.cuda.synchronize()
            rc = lib.project(*ptrs, 0, width)
            if rc:
                raise RuntimeError(f'Merger projection failed with code {rc}')
            torch.cuda.synchronize()
            print('Q25_MERGE_LINEAR', ROWS, width, flush=True)
            return y
        layer.forward = forward

    def gelu(x):
        verify(x)
        x = x.contiguous()
        y = torch.empty_like(x)
        ptrs = [x.data_ptr(), y.data_ptr()]
        torch.cuda.synchronize()
        rc = lib.merge_gelu(*ptrs, x.numel())
        if rc:
            raise RuntimeError(f'Merger GELU failed with code {rc}')
        torch.cuda.synchronize()
        return y

    linear(module.mlp[0], 5120)
    module.mlp[1].forward = gelu
    linear(module.mlp[2], 2048)
