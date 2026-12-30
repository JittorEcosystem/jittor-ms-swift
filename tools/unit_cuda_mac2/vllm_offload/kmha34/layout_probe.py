"""Isolate vLLM's q/k row writes and V padding. No model, attention or device launch."""
import os,sys
from pathlib import Path
from types import SimpleNamespace
assert os.getenv('CUDA_VISIBLE_DEVICES') == '' and not os.getenv('SLURM_JOB_ID')
sys.path.insert(0,str(Path.cwd()))
from worker import torch,envs
from vllm.model_executor.models.deepseek_v2 import DeepseekV2Attention
import numpy as np
assert envs.VLLM_MLA_DISABLE
def check(n):
    rng=np.random.default_rng(319377+n)
    def vals(*shape):
        return rng.integers(-110,110,size=shape).astype(np.float32)
    def tensor(x):
        return torch.tensor(x,dtype=torch.bfloat16)
    q,latent,kv=vals(n,16,192),vals(n,576),vals(n,16,256)
    qr,kr=vals(n,16,64),vals(n,1,64)
    def compare(name,x,y):
        assert x.dtype==torch.bfloat16
        a=x.float().numpy()
        assert a.shape==y.shape
        bad=int(np.count_nonzero(a!=y))
        print('CHECK',n,name,a.size,bad,flush=True)
        assert bad==0
    def rope(pos,x,y):
        compare('q_split',x,q[...,128:])
        compare('k_split',y,latent[:,None,512:])
        return tensor(qr),tensor(kr)
    def attn(x,y,z):
        compare('q_write',x,np.concatenate([q[...,:128],qr],axis=-1))
        compare('k_broadcast',y,np.concatenate([kv[...,:128],np.broadcast_to(kr,(n,16,64))],axis=-1))
        compare('v_pad',z,np.pad(kv[...,128:],((0,0),(0,0),(0,64))).reshape(n,-1))
        return z
    ctx=SimpleNamespace(num_local_heads=16,qk_head_dim=192,qk_nope_head_dim=128,qk_rope_head_dim=64,v_head_dim=128,
        kv_lora_rank=512,q_lora_rank=None,q_proj=lambda h:(tensor(q.reshape(n,-1)),None),
        kv_a_proj_with_mqa=lambda h:(tensor(latent),None),kv_a_layernorm=lambda x:x,
        kv_b_proj=lambda x:(tensor(kv.reshape(n,-1)),None),rotary_emb=rope,attn=attn,o_proj=lambda x:(x,None))
    out=DeepseekV2Attention.forward(ctx,None,None,None)
    compare('v_trim',out,kv[...,128:].reshape(n,-1))
for n in (1,808):check(n)
