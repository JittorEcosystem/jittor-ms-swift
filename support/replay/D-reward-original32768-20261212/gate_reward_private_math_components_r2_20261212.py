"""Actual model RoPE/attention code against the frozen original full-shape trace."""
import argparse,hashlib,importlib,json,os,sys,types
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
T=Path('/home/xinshen/_state/jittor-ms-swift-cuda-20261102/server-codex/migration-20261108/workers/support-unit-sol-d');M=T/'evidence/reward-approved-math-20261210';S=T/'runtime/reward-sdpa-full-model-20261209';N=M/'first-wo-attn-r3-256668/native/frozen-first-wo';ref=json.loads((N/'report.json').read_text());assert ref['observation_preserves_packed_first_two']
assert hashlib.sha256((S/'modeling_internlm2.py').read_bytes()).hexdigest()=='6e7256f52877137d3f21407dc587ba5496f2521d9130e9a74e8c134c17c075bf'
import torch,jittor as jt
from safetensors import safe_open
from reward_private_pow_sdpa_adapter_r2_20261212 import install
stats=install();assert hasattr(torch,'_torch_compat_install_context')
pkg=types.ModuleType('d_reward_frozen_component_model');pkg.__path__=[str(S)];sys.modules[pkg.__name__]=pkg
mod=importlib.import_module(pkg.__name__+'.modeling_internlm2');cfgmod=importlib.import_module(pkg.__name__+'.configuration_internlm2')
if a.preflight_only:
    original_default=torch.get_default_dtype();torch.set_default_dtype(torch.float16)
    try:rotary=mod.InternLM2RotaryEmbedding(128,max_position_embeddings=32768,base=1000000.)
    finally:torch.set_default_dtype(original_default)
    inv=np.asarray(rotary.inv_freq.detach().cpu().numpy());gold=np.load(ref['tensors']['inv_freq']['file']);assert np.array_equal(inv.view('u4'),gold.view('u4'))
    print(json.dumps(dict(actual_model_import_ready=True,original_cpu_rope64_bitwise=True,stats=stats,gpu_used=0)));raise SystemExit(0)
assert a.out and torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(8,9)
a.out.mkdir(parents=True,exist_ok=False)
torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
trace={};records={}
def original_input(name):return np.load(ref['tensors'][name]['file'],mmap_mode='r')
def check(name,value):
    x=np.asarray(value.detach().cpu().numpy());gold=ref['tensors'][name];sha=hashlib.sha256(x.tobytes()).hexdigest();same=list(x.shape)==gold['shape'] and str(x.dtype)==gold['dtype'] and sha==gold['values_sha256'];row=dict(name=name,shape=list(x.shape),dtype=str(x.dtype),device=str(value.device),sha256=sha,native_sha256=gold['values_sha256'],bitwise_equal=same)
    if not same and gold.get('file'):
        y=original_input(name);row['unequal']=int(np.count_nonzero(x!=y));row['max_abs']=float(np.max(np.abs(x.astype('float64')-y.astype('float64'))))
    records[name]=row
    (a.out/'capture-progress.json').write_text(json.dumps(dict(records=records,stats=dict(stats)),indent=2)+'\n')
    assert same,row
with torch.no_grad():
    old_dtype=torch.get_default_dtype();torch.set_default_dtype(torch.float16)
    try:attn=mod.InternLM2Attention(cfgmod.InternLM2Config.from_pretrained(str(S)),layer_idx=0)
    finally:torch.set_default_dtype(old_dtype)
    check('inv_freq',attn.rotary_emb.inv_freq)
    attn.wqkv.weight=torch.nn.Parameter(torch.from_numpy(np.array(original_input('wqkv_raw_Q'),copy=True)),requires_grad=False)
    wo=None
    for shard in sorted(S.glob('model-*-of-*.safetensors')):
        with safe_open(str(shard),framework='np') as f:
            key='model.layers.0.attention.wo.weight'
            if key in f.keys():wo=np.array(f.get_tensor(key),dtype=np.float16,copy=True);break
    assert wo is not None
    attn.wo.weight=torch.nn.Parameter(torch.from_numpy(wo),requires_grad=False);attn=attn.to('cuda').eval()
    class WoTrace(torch.nn.Module):
        def __init__(self,layer):super().__init__();self.layer=layer
        def forward(self,value):trace['wo_input']=value;return self.layer(value)
    attn.wo=WoTrace(attn.wo)
    original_rearrange=mod.rearrange
    def rearrange(value,pattern,*args,**kwargs):
        if pattern=='b q (h gs d) -> b q h gs d':trace['qkv_output']=value
        return original_rearrange(value,pattern,*args,**kwargs)
    mod.rearrange=rearrange
    original_rope=mod.apply_rotary_pos_emb
    def rope(*args,**kwargs):
        result=original_rope(*args,**kwargs);trace.update(q_before_rope=args[0],k_before_rope=args[1],cos=args[2],sin=args[3],q_after_rope=result[0],k_after_rope=result[1]);return result
    mod.apply_rotary_pos_emb=rope
    functional=mod.F;fwd=functional.scaled_dot_product_attention
    def sdpa(*args,**kwargs):
        result=fwd(*args,**kwargs);trace.update(sdpa_q=args[0],sdpa_k=args[1],sdpa_v=args[2],sdpa_output=result);return result
    class FunctionalProxy:
        def __getattr__(self,name):return sdpa if name=='scaled_dot_product_attention' else getattr(functional,name)
    mod.F=FunctionalProxy()
    mask=np.empty((1,1,32768,32768),dtype=np.float16);cols=np.arange(32768,dtype=np.int32)[None,:]
    for i in range(0,32768,256):mask[0,0,i:i+256]=np.where(cols>np.arange(i,i+256,dtype=np.int32)[:,None],np.float16(-65504),np.float16(0))
    h=hashlib.sha256()
    for i in range(32768):h.update(mask[0,0,i].tobytes())
    assert h.hexdigest()==ref['state']['mask']['values_sha256']
    mask=torch.from_numpy(mask).to('cuda')
    hidden=torch.from_numpy(np.array(original_input('norm_input'),copy=True)).to('cuda');positions=torch.arange(32768,dtype=torch.int64,device='cuda').unsqueeze(0)
    result=attn(hidden,attention_mask=mask,position_ids=positions,use_cache=False,output_attentions=False)
    assert result[0].device.type=='cuda' and result[0].dtype==torch.float16 and tuple(result[0].shape)==(1,32768,2048)
    for name in ['qkv_output','q_before_rope','k_before_rope','cos','sin','q_after_rope','k_after_rope','sdpa_q','sdpa_k','sdpa_v','sdpa_output','wo_input']:check(name,trace[name])
assert stats['cpu_pow_calls']>=1 and stats['efficient_attention_calls']==1 and jt.core.backend_fallback_count()==0
r=dict(passed=True,diagnostic_only=True,official_pass_credit=False,step=os.environ['SLURM_JOB_ID']+'.'+os.environ['SLURM_STEP_ID'],actual_gpus=1,device=torch.cuda.get_device_name(0),stats=dict(stats),fallback=jt.core.backend_fallback_count(),records=records)
(a.out/'report.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
