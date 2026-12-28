"""Scoped 36-layer prefill experiment on the single video request."""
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
    decoder = model.language_model.model
    if len(decoder.layers) != 36:
        raise ValueError('Unexpected video decoder depth')
    for index, layer in enumerate(decoder.layers):
        install_block(layer, index, torch)
    install_sum(decoder.norm, torch)


def install_block(first, index, torch):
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

    if index == 0:
        norm.forward = normalized
    else:
        install_sum(norm, torch)
    rope.forward = rotate

    install_sum(first.post_attention_layernorm, torch)
    attention = first.self_attn.attn
    if (attention.attn_backend.forward_includes_kv_cache_update
            or attention.kv_sharing_target_layer_name is not None):
        raise ValueError('Expected independent KV updates')
    causal = load_attention()
    def prefill(layer, query, key, value, kv_cache, attn_metadata,
                output, output_scale=None, output_block_scale=None):
        if (layer is not attention or output_scale is not None or output_block_scale is not None
                or attn_metadata.num_actual_tokens != 2716 or attn_metadata.max_query_len != 2716
                or attn_metadata.max_seq_len != 2716 or not kv_cache.is_cuda):
            raise ValueError('Expected a single full video prefill with separate KV writes')
        cu = attn_metadata.query_start_loc.contiguous()
        if cu.dtype != torch.int32 or cu.cpu().numpy().tolist() != [0,2716]:
            raise ValueError('Unexpected sequence boundaries')
        for tensor, heads in ((query,16),(key,2),(value,2),(output,16)):
            if tuple(tensor.shape) != (2716,heads,128) or tensor.dtype != torch.bfloat16:
                raise ValueError('Expected BF16 GQA video prefill')
        args = [query.contiguous(),key.contiguous(),value.contiguous(),cu,output,
                torch.empty((16,2716),device=query.device,dtype=torch.float32)]
        if any(not t.is_cuda or t.device != query.device for t in args):
            raise ValueError('Attention buffers must be colocated')
        pointers = [t.data_ptr() for t in args]
        torch.cuda.synchronize()
        rc = causal(*pointers,2716,64)
        if rc:
            raise RuntimeError(f'Causal kernel returned {rc}')
        torch.cuda.synchronize()
        print('VIDEO_CAUSAL_64', layer.layer_name, flush=True)
        return output
    attention.impl.forward = prefill


def load_attention():
    op = ct.CDLL(str(Path(__file__).with_name('fast.so'))).causal
    op.argtypes = [ct.c_void_p]*6 + [ct.c_int]*2
    op.restype = ct.c_int
    return op


def load_norm8():
    op = ct.CDLL(str(Path(__file__).with_name('post.so'))).norm8
    op.argtypes = [ct.c_void_p]*3 + [ct.c_int]
    op.restype = ct.c_int
    return op


def install_sum(post, torch):
    norm8 = load_norm8()
    if post.variance_epsilon != 1e-6 or tuple(post.weight.shape) != (2048,):
        raise ValueError('Unexpected post-attention RMSNorm')
    def normalize_sum(x, residual):
        if (tuple(x.shape) != (2716,2048) or tuple(x.shape) != tuple(residual.shape)
                or x.dtype != torch.bfloat16 or residual.dtype != x.dtype or post.weight.dtype != x.dtype):
            raise ValueError('Unexpected post-attention residual')
        value = (x + residual).contiguous()
        y = torch.empty_like(value)
        args = [value, post.weight.contiguous(), y]
        if not all(t.is_cuda and t.device == x.device for t in args):
            raise ValueError('Unexpected sum device')
        ptrs = [t.data_ptr() for t in args]
        torch.cuda.synchronize()
        rc = norm8(*ptrs, 2716)
        if rc:
            raise RuntimeError(f'Norm status {rc}')
        torch.cuda.synchronize()
        print('VIDEO_NORM8',tuple(y.shape),flush=True)
        return y, value
    post.forward = normalize_sum
