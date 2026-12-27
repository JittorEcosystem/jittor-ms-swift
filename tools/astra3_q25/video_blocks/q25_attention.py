"""First-block, inference-only operator for two isolated Qwen2.5-VL profiles."""
import ctypes as ct
from pathlib import Path

import numpy as np

IMAGE = 'tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl'
GRIDS = {IMAGE: (1, 54, 54), IMAGE + '_video': (9, 26, 46)}


def positions(grid):
    t, h, w = grid
    coords = []
    starts = [0]
    for _ in range(t):
        for i in range(0, h, 8):
            for j in range(0, w, 8):
                for a in range(i, min(i + 8, h), 2):
                    for b in range(j, min(j + 8, w), 2):
                        coords.extend([(a, b), (a, b + 1), (a + 1, b), (a + 1, b + 1)])
                starts.append(len(coords))
    return np.asarray(coords, np.int32), np.asarray(starts, np.int32)


def load_op():
    library = ct.CDLL(str(Path(__file__).with_name('visual_attention.so')))
    fn = library.visual_attention
    fn.argtypes = [ct.c_void_p] * 7 + [ct.c_int, ct.c_int]
    fn.restype = ct.c_int
    return fn


def install(visual, node, full=False):
    import torch
    import jittor as jt
    if not issubclass(torch.Tensor, jt.Var) or jt.runtime.backend_fallback != 'error':
        raise RuntimeError('Expected strict Jittor placement')
    grid = GRIDS[node]
    block = visual.blocks[0].attn
    original = block.forward
    op = load_op()
    coords, starts = positions(grid)
    n = len(coords)
    if full:
        if node != IMAGE + '_video' or grid != (9, 26, 46):
            raise ValueError('Unverified full attention grid')
        starts = np.arange(0, n + 1, grid[1] * grid[2], dtype=np.int32)

    def forward(x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                max_seqlen, sequence_lengths):
        if tuple(x.shape) != (n, 1, 1280) or not getattr(block, '_astra_grid_verified', False):
            return original(x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                            max_seqlen, sequence_lengths)
        if not x.is_cuda or x.dtype != torch.bfloat16 or torch.cuda.device_count() != 1:
            raise RuntimeError('Unexpected BF16 input placement')
        if not np.array_equal(cu_seqlens.cpu().numpy().reshape(-1), starts):
            raise ValueError('Window boundaries differ from the input grid')
        packed, _ = block.qkv(x)
        packed = packed.contiguous()
        if tuple(packed.shape) != (n, 1, 3840) or packed.dtype != x.dtype:
            raise ValueError('Unexpected QKV layout')
        xy = torch.from_numpy(coords).to(device=x.device).contiguous()
        cu = cu_seqlens.to(device=x.device, dtype=torch.int32).contiguous()
        scratch = torch.empty_like(packed)
        context = torch.empty((n, 1, 1280), dtype=x.dtype, device=x.device)
        lse = torch.empty((16, n), dtype=torch.float32, device=x.device)
        freq = torch.empty((n, 40), dtype=torch.float32, device=x.device)
        tensors = (packed, xy, cu, scratch, context, lse, freq)
        if not all(t.is_cuda and t.device == x.device for t in tensors) or xy.dtype != torch.int32:
            raise RuntimeError('Invalid attention buffers')
        ptrs = [t.data_ptr() for t in tensors]
        torch.cuda.synchronize()
        rc = op(*ptrs, n, len(starts) - 1)
        if rc:
            raise RuntimeError(f'Visual attention CUDA error {rc}')
        torch.cuda.synchronize()
        print('Q25_VISUAL_ATTENTION', node, n, len(starts) - 1, flush=True)
        result, _ = block.proj(context)
        return result

    block.forward = forward
