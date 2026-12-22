# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for isolated MiniCPM-V 4.6 inference with Jittor CUDA reductions.
# Adapted from transformers 5.7.0, models/qwen3_5/modeling_qwen3_5.py.
"""Numerical portion of the configured replay, extracted from Step 291034.0."""
from __future__ import annotations

import jittor as jt
import torch
import transformers

if transformers.__version__ != "5.7.0" or not issubclass(torch.Tensor, jt.Var):
    raise RuntimeError("Requires Transformers 5.7.0 and the Jittor torch shim")
if not jt.flags.use_cuda or torch.cuda.device_count() != 1:
    raise RuntimeError("Requires exactly one visible CUDA device")

import torch.nn.functional as F
calls=0
def row_scan(x):
 assert x.shape[-1]==64 and x.numel()==4096 and x.is_cuda
 return jt.code(x.shape,'float32',[x.contiguous()],cuda_src=r"""
 __global__ void split_scan(const float* src,float* dst){
  int line=blockIdx.x, t=threadIdx.x;
  int i=line*64+t;
  float carry=0;
  for(int base=0;base<64;base+=32){
   float v=src[i+base];
   if(!t)v+=carry;
   for(int stride=1;stride<=16;stride*=2){
    float left=__shfl_sync(0xffffffff,v,(t&~(2*stride-1))+stride-1);
    if(t&stride)v+=left;
   }
   dst[i+base]=v;
   carry=__shfl_sync(0xffffffff,v,31);
  }
 }
 split_scan<<<64,32>>>(in0_p,out0_p);
 """)
def apply_rows(x,lanes):
 assert x.is_cuda and x.shape[-1]==x.shape[-2]==64
 return jt.code(x.shape,'float32',[x.contiguous()],cuda_src=r"""
 __global__ void lower_delta(const float* src,float* dst){
  const int col=threadIdx.x;
  const int off=blockIdx.x*4096;
  for(int row=0;row<64;row++){
   float sums[LANES]={};
   if(col<row){
    for(int k=0;k<row;k++){
     float term=__fmul_rn(src[off+row*64+k],dst[off+k*64+col]);
     sums[k%LANES]=__fadd_rn(sums[k%LANES],term);
    }
   }
   float val=sums[0];
   for(int k=1;k<LANES;k++)val=__fadd_rn(val,sums[k]);
   dst[off+row*64+col]=__fadd_rn(src[off+row*64+col],val);
   __syncthreads();
  }
 }
 lower_delta<<<in0->num/4096,64>>>(in0_p,out0_p);
 """.replace('LANES',str(lanes)))
def key_sum(x):
 import jittor as jt
 w=x.shape[-1]
 assert w==128 and x.is_cuda and not x.requires_grad
 z=(x*x).float().contiguous()
 src=r"""
 __global__ void key_sum_dev(const float* x,float* y) {
   int lane=threadIdx.x;
   int row=blockIdx.x;
   float a=0,b=0,c=0,d=0;
   for(int i=row*WIDTH+lane;i<(row+1)*WIDTH;i+=128){
      a=__fadd_rn(a,x[i]);
      b=__fadd_rn(b,x[i+32]);
      c=__fadd_rn(c,x[i+64]);
      d=__fadd_rn(d,x[i+96]);
   }
   float s=((a+b)+c)+d;
   for(int i=16;i>0;i>>=1)s+=__shfl_down_sync(0xffffffffu,s,i);
   if(!lane)y[row]=s;
 }
 key_sum_dev<<<in0->num/WIDTH,32>>>(in0_p,out0_p);
 """.replace('WIDTH',str(w))
 return jt.code(list(z.shape[:-1])+[1],'float32',[z],cuda_src=src).type_as(x)


def l2norm(x: torch.FloatTensor, dim: int = -1, eps: float = 1e-6):
    """This function is intended to align with the l2norm implementation in the FLA library."""
    inv_norm = torch.rsqrt(key_sum(x) + eps)
    return x * inv_norm


def torch_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    global calls
    calls+=1
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    # reshape to chunks
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    # chunk decay
    g = row_scan(g)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    attn=apply_rows(attn,4)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    # for each chunk
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state



def row_inv(x,eps):
 import jittor as jt
 w=x.shape[-1]
 assert w in (128,256,1024,4096) and x.is_cuda and not x.requires_grad
 z=x.float().contiguous()
 if w==1024 and z.numel()==1024:
  src=r"""
  __global__ void single_inv(const float* x,float* y) {
   __shared__ float tmp[256];
   int t=threadIdx.x;
   float acc=0;
   for(int i=4*t;i<4*t+4;i++)acc=__fadd_rn(acc,__fmul_rn(x[i],x[i]));
   tmp[t]=acc;
   for(int n=128;n>=32;n>>=1){
    __syncthreads();
    if(t<n)tmp[t]=__fadd_rn(tmp[t],tmp[t+n]);
   }
   __syncthreads();
   if(t<32){
    float val=tmp[t];
    for(int n=16;n>0;n>>=1)val=__fadd_rn(val,__shfl_down_sync(0xffffffffu,val,n));
    if(!t)y[0]=rsqrtf(val/1024.f+EPSILON);
   }
  }
  single_inv<<<1,256>>>(in0_p,out0_p);
  """.replace('EPSILON',format(eps,'.9e')+'f')
  return jt.code(list(z.shape[:-1])+[1],'float32',[z],cuda_src=src)
 src=r"""
 __global__ void row_inv_dev(const float* x,float* y) {
   int lane=threadIdx.x;
   int row=blockIdx.x;
   float a=0,b=0,c=0,d=0;
   for(int i=row*WIDTH+lane*4;i<(row+1)*WIDTH;i+=128){
      a=__fadd_rn(a,__fmul_rn(x[i],x[i]));
      b=__fadd_rn(b,__fmul_rn(x[i+1],x[i+1]));
      c=__fadd_rn(c,__fmul_rn(x[i+2],x[i+2]));
      d=__fadd_rn(d,__fmul_rn(x[i+3],x[i+3]));
   }
   float s=((a+b)+c)+d;
   for(int i=16;i>0;i>>=1)s+=__shfl_down_sync(0xffffffffu,s,i);
   if(!lane)y[row]=rsqrtf(s/WIDTH+EPSILON);
 }
 row_inv_dev<<<in0->num/WIDTH,32>>>(in0_p,out0_p);
 """.replace('WIDTH',str(w)).replace('EPSILON',format(eps,'.9e')+'f')
 return jt.code(list(z.shape[:-1])+[1],'float32',[z],cuda_src=src)


from types import MethodType
def replay(self,x):
 t=x.detach().float()
 return (t*row_inv(t,self.eps)*(1.+self.weight.float())).type_as(x)
def gated(module,x,gate=None):
 assert tuple(x.shape)==tuple(gate.shape) and tuple(x.shape) in ((231*16,128),(16,128)), (x.shape,gate.shape)
 t=x.detach().float()
 inverse=row_inv(t,module.variance_epsilon)
 result=module.weight*(t*inverse).to(x.dtype)
 z=gate.float().contiguous()
 swish=jt.code(z.shape,'float32',[z],cuda_src=r'''
 __global__ void silu_f32(const float* in,float* out,int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n)out[i]=__fdiv_rn(in[i],__fadd_rn(1.f,expf(-in[i])));
 }
 silu_f32<<<(in0->num+255)/256,256>>>(in0_p,out0_p,in0->num);
 ''')
 return (result*swish).to(x.dtype)

def reduce_state(x):
 assert tuple(x.shape)==(1,16,128,128) and x.is_cuda and x.dtype==torch.float32
 return jt.code([1,16,128],'float32',[x.contiguous()],cuda_src=r'''
 __global__ void state_sum(const float *x,float *y){
  int head=blockIdx.x, col=threadIdx.x;
  float z[4]={};
  for(int r=0;r<4;r++){
   float v[4]={};
   for(int i=r;i<128;i+=4){
    int a=(i/4)%4;
    v[a]=__fadd_rn(v[a],x[(head*128+i)*128+col]);
   }
   z[r]=__fadd_rn(__fadd_rn(__fadd_rn(v[0],v[1]),v[2]),v[3]);
  }
  y[head*128+col]=__fadd_rn(__fadd_rn(z[0],z[2]),__fadd_rn(z[1],z[3]));
 }
 state_sum<<<16,128>>>(in0_p,out0_p);
 ''')
def recurrent_impl(fn):
 import inspect
 assert fn.__name__=='torch_recurrent_gated_delta_rule'
 text=inspect.getsource(fn)
 for var in ('k_t','q_t'):
  term='(last_recurrent_state * '+var+'.unsqueeze(-1))'
  assert text.count(term+'.sum(dim=-2)')==1
  text=text.replace(term+'.sum(dim=-2)','reduce_state'+term)
 env=dict(fn.__globals__,reduce_state=reduce_state,l2norm=l2norm)
 exec(compile(text,'<isolated recurrent reduction>','exec'),env)
 return env[fn.__name__]

def configure(model):
 l=model.model.language_model
 if getattr(l,'_delta57_active',False):return
 counts=[0,0]
 for name,layer in l.named_modules():
  if type(layer).__name__=='Qwen3_5RMSNorm' and layer.weight.shape[0] in (256,1024):
   layer.forward=MethodType(replay,layer)
   counts[0]+=1
  if type(layer).__name__=='Qwen3_5GatedDeltaNet':
   assert layer.chunk_gated_delta_rule.__name__=='torch_chunk_gated_delta_rule'
   assert type(layer.norm).__name__=='Qwen3_5RMSNormGated'
   layer.norm.forward=MethodType(gated,layer.norm)
   layer.chunk_gated_delta_rule=torch_chunk_gated_delta_rule
   layer.recurrent_gated_delta_rule=recurrent_impl(layer.recurrent_gated_delta_rule)
   counts[1]+=1
 assert counts[0]>0 and counts[1]>0
 l._delta57_active=True
 print('norm and delta modules',counts,flush=True)
