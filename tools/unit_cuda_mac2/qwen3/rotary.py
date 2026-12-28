import os,sys,json,hashlib,socket
from pathlib import Path
def offline(self,address):
 if self.family in (socket.AF_INET,socket.AF_INET6):raise RuntimeError("offline")
 return connect(self,address)
connect=socket.socket.connect
socket.socket.connect=offline
import numpy as np
import torch,jittor as jt,transformers
from transformers import AutoConfig,AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from frequency import frequencies
assert transformers.__version__=='4.56.2' and issubclass(torch.Tensor,jt.Var)
print(torch.__file__,jt.__file__,transformers.__version__)
cfg=AutoConfig.from_pretrained(os.environ['MODEL'],local_files_only=True)
tok=AutoTokenizer.from_pretrained(os.environ['MODEL'],local_files_only=True)
assert tok.encode('hello') and cfg.model_type=='qwen3' and cfg.head_dim==128 and cfg.rope_theta==1000000
n,c=[json.loads((Path(os.environ['Q'])/'278082'/s/'full-trajectory-result.json').read_bytes()) for s in ('native','candidate')]
limit=max(v["prefix_tokens"] for r in n["requests"] for v in r["forwards"])
assert limit==103
def fixed(config,device=None,**kw):
 assert config is cfg
 return torch.from_numpy(frequencies(config.rope_theta,config.head_dim)).to(device),1.0
check='check' in sys.argv
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
states=[]
evidence={'positions':limit}
if not check:
 assert jt.flags.use_cuda and torch.cuda.device_count()==1 and '4090' in torch.cuda.get_device_name(0)
for tag,z in [('before',c),('after',n)]:
 if tag=='after':ROPE_INIT_FUNCTIONS['default']=fixed
 m=Qwen3RotaryEmbedding(config=cfg,device='cpu')
 ref=z['state'][0]['buffers'][0]
 h=digest(m.inv_freq.detach().float().cpu().numpy())
 print(tag,h,ref['canonical_SHA256'])
 assert h==ref['canonical_SHA256']
 evidence[tag]=h
 if check:continue
 m=m.to('cuda:0')
 x=torch.empty((1,limit,128),dtype=torch.bfloat16,device='cuda:0')
 ids=torch.arange(limit,dtype=torch.long,device='cuda:0').reshape(1,-1)
 values=m(x,ids)
 assert m.inv_freq.is_cuda and len(values)==2 and digest(m.inv_freq.detach().float().cpu().numpy())==h
 assert all(v.is_cuda and v.dtype==torch.bfloat16 and list(v.shape)==[1,limit,128] for v in values)
 states.append([v.detach().float().cpu().numpy().copy() for v in values])
if check:
 print('PASS rotary')
 sys.exit()
assert jt.core.backend_fallback_count()==0 and 'libtorch_cuda.so' not in Path('/proc/self/maps').read_text()
evidence['fallback']=0
for k,a,b in zip(['cos','sin'],*states):
 print(k,np.count_nonzero(a!=b))
 assert np.isfinite(a).all() and np.array_equal(a,b)
 evidence[k]=dict(values=a.size,sha256=digest(a),different=0)
(Path(os.environ['OUT'])/'rotary.json').write_text(json.dumps(evidence,indent=2))
print(evidence)
