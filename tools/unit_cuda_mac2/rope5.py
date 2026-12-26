"""Retain FP32 intermediate rounding in the Llama 3 interpolation interval."""
import math
import torch
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

def init(config,device=None,seq_len=None,**kw):
    import jittor as jt
    assert config.model_type=='llama' and config.rope_scaling['rope_type']=='llama3'
    f=config.rope_scaling
    x,scale=ROPE_INIT_FUNCTIONS['default'](config,device,seq_len,**kw)
    wl=2*math.pi/x
    t=f['original_max_position_embeddings']
    lower=t/f['high_freq_factor']
    upper=t/f['low_freq_factor']
    lo=torch.where(wl>upper,x/f['factor'],x)
    s=(t/wl-f['low_freq_factor'])/(f['high_freq_factor']-f['low_freq_factor'])
    left=(1-s)*lo/f['factor']
    right=s*lo
    jt.Var.sync(left)
    jt.Var.sync(right)
    return torch.where((wl>=lower)&(wl<=upper),left+right,lo),scale

def install():
    ROPE_INIT_FUNCTIONS['llama3']=init
