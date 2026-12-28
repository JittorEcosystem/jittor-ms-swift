"""Independent FP32 RoPE power evaluation for the Valley Qwen2 decoder."""
import ctypes,hashlib,json,os
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
def frequencies(theta,dim):
    libpath=base.parent/'mac2-guard26/standalone.so'
    assert hashlib.sha256(libpath.read_bytes()).hexdigest()=='c755c916df66b42878df348378d8a01732aed13086b8b73ae8e583fe768b0343'
    power=ctypes.CDLL(str(libpath)).xpowf
    power.argtypes=[ctypes.c_float,ctypes.c_float]
    power.restype=ctypes.c_float
    return np.reciprocal(np.array([power(theta,i/dim) for i in range(0,dim,2)],dtype=np.float32))
if __name__=='__main__':
    cfg=json.loads((base/'Valley-Eagle-7B/config.json').read_text())
    result=frequencies(cfg['rope_theta'],cfg['hidden_size']//cfg['num_attention_heads'])
    target=json.loads((base/'312834.0/state.json').read_text())['buffer:model.rotary_emb.inv_freq'][2]
    print(result.shape,hashlib.sha256(result.tobytes()).hexdigest(),target)
    assert hashlib.sha256(result.tobytes()).hexdigest()==target
def install():
    import torch
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    original=ROPE_INIT_FUNCTIONS['default']
    def init(config=None,device=None,seq_len=None,**kw):
        if config is None or kw or getattr(config,'rope_theta',None)!=1000000. or config.hidden_size!=3584 or config.num_attention_heads!=28:
            return original(config,device,seq_len,**kw)
        dim=int((getattr(config,'head_dim',None) or config.hidden_size//config.num_attention_heads)*getattr(config,'partial_rotary_factor',1.0))
        assert dim==128 and not config.rope_scaling
        values=frequencies(config.rope_theta,dim)
        print('Valley FP32 RoPE',hashlib.sha256(values.tobytes()).hexdigest(),flush=True)
        return torch.from_numpy(values).to(device=device) if device is not None else torch.from_numpy(values),1.0
    ROPE_INIT_FUNCTIONS['default']=init
