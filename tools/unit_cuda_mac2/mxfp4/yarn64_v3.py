import ctypes
from pathlib import Path
import numpy as np
import torch
import transformers.modeling_rope_utils as ru

def powers(base,dim):
    assert dim==64 and base==150000.
    power=ctypes.CDLL(str(Path(__file__).with_name("standalone.so"))).xpowf
    power.argtypes=[ctypes.c_float]*2
    power.restype=ctypes.c_float
    values=np.asarray([power(base,k/dim) for k in range(0,dim,2)],dtype=np.float32)
    return values

# YARN initialization is independent of the input tokens. Round each operation
# to float32 to avoid fusing the two interpolation terms.
def install():
    import math
    original=ru.ROPE_INIT_FUNCTIONS['yarn']
    def init(config,device=None,seq_len=None,**kw):
        if config.model_type!='gpt_oss':
            return original(config,device,seq_len,**kw)
        f=config.rope_scaling
        base,dim=config.rope_theta,config.head_dim
        assert dim==64 and base==150000 and f['truncate'] is False
        factor=f['factor']
        assert factor==32 and f['original_max_position_embeddings']==4096
        _,scale=original(config,device,seq_len,**kw)
        p=powers(base,dim)
        def coord(rot):
            return dim*math.log(f['original_max_position_embeddings']/(rot*2*math.pi))/(2*math.log(base))
        lo=max(coord(f['beta_fast']),0)
        hi=min(coord(f['beta_slow']),dim-1)
        w=1-np.clip((np.arange(dim//2,dtype=np.float32)-np.float32(lo))/np.float32(hi-lo),0,1)
        inv=(1/(np.float32(factor)*p))*(1-w)+(1/p)*w
        return torch.tensor(inv,dtype=torch.float32,device=device),scale
    ru.ROPE_INIT_FUNCTIONS['yarn']=init
