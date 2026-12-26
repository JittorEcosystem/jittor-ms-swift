"""Task-local Qwen3 default RoPE initializer using independent FP32 SLEEF powers."""
import ctypes
from pathlib import Path
import numpy as np

def frequencies(theta,width):
    assert theta==1000000 and width==128
    powf=ctypes.CDLL(str(Path(__file__).resolve().with_name('standalone.so'))).xpowf
    powf.argtypes=[ctypes.c_float,ctypes.c_float]
    powf.restype=ctypes.c_float
    exponents=np.arange(0,width,2,dtype=np.float32)/np.float32(width)
    powers=np.asarray([powf(theta,float(x)) for x in exponents],dtype=np.float32)
    return np.reciprocal(powers)

def install():
    import torch
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    def init(config,device=None,seq_len=None,**kwargs):
        assert not kwargs and config.model_type=='qwen3' and not config.rope_scaling
        assert getattr(config,'partial_rotary_factor',1.0)==1.0
        values=frequencies(config.rope_theta,config.head_dim)
        return torch.tensor(values,dtype=torch.float32,device=device),1.0
    ROPE_INIT_FUNCTIONS['default']=init
