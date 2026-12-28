import torch,sys,inspect,os
from transformers.integrations import mxfp4 as mx
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
import triton_kernels as tk
from pair_load import install
def expert():return mx.Mxfp4GptOssExperts(GptOssConfig(hidden_size=64,intermediate_size=64,num_local_experts=2))
class Early(Exception):pass
original=mx.load_and_swizzle_mxfp4
def trace(frame,event,arg):
 if event=='line' and frame.f_code is original.__code__ and 'local_experts' in frame.f_locals:
  raise Early
 return trace
def check(module,k):
 name='down_proj_'+k
 val=torch.ones(tuple(getattr(module,name).shape),dtype=torch.uint8)
 sys.settrace(trace)
 try:mx.load_and_swizzle_mxfp4(module,'experts.'+name,val,'cuda:0',tk)
 except Early:return True
 finally:sys.settrace(None)
 return False
for first in ['blocks','scales']:
 assert check(expert(),first)
 print(first,'upstream entered packing before peer arrived')
install()
for first,second in [('blocks','scales'),('scales','blocks')]:
 e=expert()
 assert not check(e,first)
 assert check(e,second)
 assert not e._received_mx
 print(first,second,'packed only on second arrival')
print('PASS arrival order')
