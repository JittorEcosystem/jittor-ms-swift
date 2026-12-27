"""Scoped layer-zero prefill experiment on the single video request."""
import ctypes as ct
import os
from pathlib import Path

def library():
    lib = ct.CDLL(str(Path(__file__).with_name('decoder.so')))
    lib.rotate.argtypes = [ct.c_void_p]*3 + [ct.c_int]*3
    lib.q25_rms.argtypes = [ct.c_void_p]*3 + [ct.c_int, ct.c_void_p]
    return lib

def enable(model, node):
    import torch
    import jittor as jt
    if (node != 'tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl_video'
            or type(model).__name__ != 'Qwen2_5_VLForConditionalGeneration'
            or os.environ.get('VLLM_PLUGINS') != 'jittor_vllm_runtime_guard'
            or not issubclass(torch.Tensor, jt.Var) or jt.runtime.backend_fallback != 'error'
            or torch.cuda.device_count() != 1):
        raise ValueError('Invalid decoder experiment')
    first = model.language_model.model.layers[0]
    norm = first.input_layernorm
    rope = first.self_attn.rotary_emb
    if norm.variance_epsilon != 1e-6 or tuple(norm.weight.shape) != (2048,):
        raise ValueError('Unexpected language RMSNorm')
    lib = library()

    def run(op, inputs, result, *params):
        args = [t.contiguous() for t in inputs]
        if any(not t.is_cuda or t.device != result.device for t in args):
            raise ValueError('Expected colocated inputs')
        pointers = [t.data_ptr() for t in (*args, result)]
        torch.cuda.synchronize()
        code = op(*pointers, *params)
        if code:
            raise RuntimeError(f'CUDA status {code}')
        torch.cuda.synchronize()
        return result

    def normalized(x, residual=None):
        if (residual is not None or tuple(x.shape) != (2716,2048)
                or x.dtype != torch.bfloat16 or norm.weight.dtype != x.dtype):
            raise ValueError('Unexpected language input')
        return run(lib.q25_rms, (x,norm.weight), torch.empty_like(x.contiguous()), 2716, None)

    def rotate(positions, query, key):
        if tuple(positions.shape) != (3,2716) or positions.dtype != torch.int64:
            raise ValueError('Unexpected prefill position shape')
        pos = positions.to(dtype=torch.int32)
        def apply(x, width):
            if tuple(x.shape) != (2716,width) or x.dtype != torch.bfloat16:
                raise ValueError('Unexpected rotary input')
            y = torch.empty((2716,width),dtype=x.dtype,device=x.device)
            return run(lib.rotate, (x,pos), y, 2716, width, 0)
        return apply(query,2048),apply(key,256)

    norm.forward = normalized
    rope.forward = rotate
