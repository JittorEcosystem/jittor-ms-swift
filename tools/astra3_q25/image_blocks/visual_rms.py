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
    if jt.flags.auto_graph_replay != 0:
        raise RuntimeError('Image worker requires replay disabled')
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
    # Only the image visual blocks, never a language layer.
    marker = b'        self.merger = Qwen2_5_VisionPatchMerger('
    assert src.count(marker) == 1
    change = b'        from visual_rms import install as install_image_norm\n        install_image_norm(self.blocks[0].norm1)\n        install_image_norm(self.blocks[0].norm2)\n'
    change += b'        from q25_attention import install as install_visual_attention\n'
    change += f'        install_visual_attention(self, {node!r})\n'.encode()
    change += b'        from image_projection import install as install_image_projection\n'
    change += f'        install_image_projection(self, {node!r})\n'.encode()
    iteration = (b'        from types import SimpleNamespace as _WindowView\n'
                 b'        if tuple(self.fullatt_block_indexes) != (7, 15, 23, 31):\n'
                 b'            raise ValueError("Unexpected full attention indices")\n'
                 b'        for _index in range(1, 32):\n'
                 b'            _block = self.blocks[_index]\n'
                 b'            install_image_norm(_block.norm1)\n'
                 b'            install_image_norm(_block.norm2)\n'
                 + f'            install_visual_attention(_WindowView(blocks=[_block]), {node!r}, full=_index in self.fullatt_block_indexes)\n'.encode())
    iteration += f'            install_image_projection(_WindowView(blocks=[_block]), {node!r})\n'.encode()
    change += iteration
    change += b'        from image_qkv_profile import install as install_first_qkv\n'
    change += (b'        for _qkv_index in range(32):\n'
               + f'            install_first_qkv(_WindowView(blocks=[self.blocks[_qkv_index]]), {node!r})\n'.encode())
    grid_marker = b'        hidden_states = x.to(device=self.device, dtype=self.dtype)'
    assert src.count(grid_marker) == 1
    grid_check = (b'        from q25_attention import GRIDS\n'
                  + f'        _verified = grid_thw is not None and len(grid_thw) == 1 and tuple(grid_thw[0]) == GRIDS[{node!r}]\n'.encode()
                  + b'        for _index in range(32):\n'
                  + b'            self.blocks[_index].attn._astra_grid_verified = _verified\n')
    patched = src.replace(marker, change + marker).replace(grid_marker, grid_check + grid_marker)
    anchor = b'            prefix=f"{prefix}.merger",\n        )\n'
    assert patched.count(anchor) == 1
    enable = (b'        from merge_profile import install as install_merger\n'
              + f'        install_merger(self, {node!r})\n'.encode())
    patched = patched.replace(anchor, anchor + enable)
    compile(patched, str(path), 'exec')
    path.write_bytes(patched)
