import inspect,ctypes
from pathlib import Path
import numpy as np
import torch
import transformers.modeling_rope_utils as ru

def powers(base,dim,device):
    assert dim==128 and base==1000000.
    power=ctypes.CDLL(str(Path(__file__).with_name("standalone.so"))).xpowf
    power.argtypes=[ctypes.c_float]*2
    power.restype=ctypes.c_float
    values=np.asarray([power(base,k/dim) for k in range(0,dim,2)],dtype=np.float32)
    return torch.tensor(values,dtype=torch.float32,device=device)

def install():
    original=ru.ROPE_INIT_FUNCTIONS['yarn']
    source=inspect.getsource(original)
    expr="base ** (torch.arange(0, dim, 2).to(device=device, dtype=torch.float) / dim)"
    assert source.count(expr)==1
    ctx=dict(vars(ru),powers=powers)
    exec(compile(source.replace(expr,"powers(base,dim,device)"),'<local-yarn>','exec'),ctx)
    ru.ROPE_INIT_FUNCTIONS['yarn']=ctx[original.__name__]
