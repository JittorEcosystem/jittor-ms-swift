import ctypes as c
from pathlib import Path

def library():
    lib=c.CDLL(str(Path(__file__).with_name('gemv.so')))
    lib.rotate.argtypes=[c.c_void_p]*3+[c.c_int]*3
    lib.gemv.argtypes=[c.c_void_p]*5+[c.c_int]
    return lib

def install_single(layer):
    import torch
    import jittor as jt
    lib=library()
    proj=layer.self_attn.qkv_proj
    rope=layer.self_attn.rotary_emb
    if (not issubclass(torch.Tensor,jt.Var) or jt.runtime.backend_fallback!='error'
            or torch.cuda.device_count()!=1 or tuple(proj.weight.shape)!=(2560,2048)
            or tuple(proj.bias.shape)!=(2560,) or proj.tp_size!=1 or proj.skip_bias_add
            or not proj.return_bias):
        raise ValueError('Invalid decode projection')
    def launch(op,src,target,*params):
        tensors=[x.contiguous() for x in src]+[target]
        if any(not x.is_cuda or x.device!=target.device for x in tensors):
            raise ValueError('Expected one CUDA device')
        ptrs=[t.data_ptr() for t in tensors]
        torch.cuda.synchronize()
        code=op(*ptrs,*params)
        if code:raise RuntimeError(f'Decode CUDA status {code}')
        torch.cuda.synchronize()
        return target
    def project(x):
        if tuple(x.shape)!=(1,2048) or any(v.dtype!=torch.bfloat16 for v in (x,proj.weight,proj.bias)):
            raise ValueError('Expected single BF16 decode')
        y=torch.empty((1,2560),device=x.device,dtype=x.dtype)
        return launch(lib.gemv,[x,proj.weight,proj.bias],y,None,0),None
    def rotate(positions,query,key):
        if tuple(positions.shape)!=(3,1) or positions.dtype!=torch.int64:
            raise ValueError('Expected MRoPE positions')
        pos=positions.to(dtype=torch.int32)
        def apply(x,width):
            if tuple(x.shape)!=(1,width) or x.dtype!=torch.bfloat16:
                raise ValueError('Unexpected decode head size')
            y=torch.empty((1,width),device=x.device,dtype=x.dtype)
            return launch(lib.rotate,[x,pos],y,1,width,0)
        return apply(query,2048),apply(key,256)
    proj.forward=project
    rope.forward=rotate
