"""Image-only BF16 output projection on the first visual block."""
import ctypes as ct
import os
from pathlib import Path


def load_op():
    library = ct.CDLL(str(Path(__file__).with_name('projection.so')))
    version = library.cublasLtGetVersion
    version.restype = ct.c_size_t
    if version() != 120205:
        raise RuntimeError('Expected cuBLASLt 12.2.5')
    fn = library.project
    fn.argtypes = [ct.c_void_p] * 5 + [ct.c_int]
    fn.restype = ct.c_int
    return fn


def install(visual, node):
    import jittor as jt
    import torch
    from q25_attention import IMAGE
    if (node != IMAGE or os.environ.get('VLLM_PLUGINS') != 'jittor_vllm_runtime_guard'
            or not issubclass(torch.Tensor, jt.Var) or jt.runtime.backend_fallback != 'error'):
        raise RuntimeError('Expected the isolated Jittor image configuration')
    attn = visual.blocks[0].attn
    proj = attn.proj
    previous = proj.forward
    op = load_op()

    def forward(x):
        if not getattr(attn, '_astra_grid_verified', False) or tuple(x.shape) != (2916, 1, 1280):
            return previous(x)
        if (proj.tp_size != 1 or proj.skip_bias_add or not proj.return_bias
                or tuple(proj.weight.shape) != (1280, 1280) or tuple(proj.bias.shape) != (1280,)):
            raise RuntimeError('Unexpected projection layout')
        operands = (x.contiguous(), proj.weight.contiguous(), proj.bias.contiguous())
        if torch.cuda.device_count() != 1 or not all(
                t.is_cuda and t.device == x.device and t.dtype == torch.bfloat16 for t in operands):
            raise RuntimeError('Expected colocated CUDA BF16 operands')
        result = torch.empty_like(operands[0])
        workspace = torch.empty((1 << 20,), device=x.device, dtype=torch.uint8)
        pointers = [t.data_ptr() for t in (*operands, result, workspace)]
        torch.cuda.synchronize()
        rc = op(*pointers, 0)
        if rc:
            raise RuntimeError(f'Fused projection failed with code {rc}')
        torch.cuda.synchronize()
        print('Q25_IMAGE_FUSED_PROJECTION', tuple(x.shape), flush=True)
        return result, None

    proj.forward = forward
