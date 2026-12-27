"""Opt-in, inference-only RMSNorm for the image profile's first visual block."""
import ctypes as ct
import hashlib
import os
from pathlib import Path


def load_op():
    lib = ct.CDLL(str(Path(__file__).resolve().with_name('q25_rms.so')))
    op = lib.q25_rms
    op.restype = ct.c_int
    op.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
    return op


def install(module):
    import jittor as jt
    import torch
    if not issubclass(torch.Tensor, jt.Var) or jt.runtime.backend_fallback != 'error':
        raise RuntimeError('The image profile requires Jittor with strict placement')
    if module.variance_epsilon != 1e-6 or tuple(module.weight.shape) != (1280,):
        raise ValueError('Unexpected visual RMSNorm configuration')
    op = load_op()

    def forward(x, residual=None):
        if x.shape[-1] != 1280 or x.dtype != torch.bfloat16 or not x.is_cuda:
            raise ValueError('Expected CUDA BF16 image activations')
        w = module.weight
        if w.dtype != x.dtype or w.device != x.device or torch.cuda.device_count() != 1:
            raise ValueError('Invalid parameter placement')
        value = x if residual is None else x + residual
        value = value.contiguous()
        weight = w.contiguous()
        result = torch.empty_like(value)
        # Materialize operands before exposing their device pointers. Keep all
        # owners alive and finish the external kernel before returning to Jittor.
        args = (value.data_ptr(), weight.data_ptr(), result.data_ptr())
        torch.cuda.synchronize()
        status = op(*args, value.numel() // 1280, None)
        if status:
            raise RuntimeError(f'Visual RMSNorm kernel error {status}')
        torch.cuda.synchronize()
        return result if residual is None else (result, value)

    module.forward = forward


def activate(root, node):
    root = Path(root).resolve()
    if (root.parent != Path('/tmp').resolve() or not root.name.startswith('astra3-qwen25-single-')
            or os.environ['VLLM_PLUGINS'] != 'jittor_vllm_runtime_guard'
            or node != 'tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl'):
        raise ValueError('Expected the private Qwen2.5-VL image profile')
    path = root / 'vllm-overlay/vllm/model_executor/models/qwen2_5_vl.py'
    assert path.resolve() == path and path.stat().st_nlink == 1
    src = path.read_bytes()
    assert hashlib.sha256(src).hexdigest() == '1a39115dd156a8da1e175eb0779f00979db99750d119365d84e127241042d52d'
    # Only the first block in the diagnostic, never a language layer.
    marker = b'        self.merger = Qwen2_5_VisionPatchMerger('
    assert src.count(marker) == 1
    change = b'        from visual_rms import install as install_image_norm\n        install_image_norm(self.blocks[0].norm1)\n        install_image_norm(self.blocks[0].norm2)\n'
    patched = src.replace(marker, change + marker)
    compile(patched, str(path), 'exec')
    path.write_bytes(patched)
