import offline,os,ast,copy,hashlib,json,subprocess,sys
import torch,transformers,swift,pytest
from swift.model import get_model_processor
from swift.template import get_template
from swift.infer_engine import TransformersEngine,InferRequest,RequestConfig
from adapter import configure
from pathlib import Path
assert transformers.__version__=='4.56.2'
print(torch.__file__,transformers.__version__,swift.__file__)
assert Path(swift.__file__).resolve().parent==offline.src/'swift'
assert subprocess.check_output([sys.executable,'-c','import os;print(os.getenv("MODEL"),os.getenv("HF_HUB_OFFLINE"))'],text=True).strip()==str(offline.model)+' 1'
offline.install()
_,processor=get_model_processor(offline.name,load_model=False)
tree=ast.parse(offline.case.read_bytes())
tools=ast.literal_eval(next(f for f in tree.body if isinstance(f,ast.Assign) and isinstance(f.targets[0],ast.Name) and f.targets[0].id=='tools').value)
msgs=ast.literal_eval(next(f for f in tree.body if getattr(f,'name','')=='_test_tool').body[0].value)
expected=processor.apply_chat_template(msgs,tools=tools,add_generation_prompt=True,tokenize=True)
def encode(t):
 return t.encode({'messages':copy.deepcopy(msgs),'tools':copy.deepcopy(tools)})['input_ids']
t=get_template(processor)
try:encode(t)
except ValueError as e:assert 'automatically match an agent_template' in str(e)
else:raise RuntimeError('unexpected upstream success')
t=get_template(processor)
configure(t)
ids=encode(t)
print('n',len(ids),len(expected))
assert ids==expected,(processor.decode(ids),processor.decode(expected))
print('PASS',hashlib.sha256(json.dumps(ids).encode()).hexdigest())
(Path(os.environ['BASE'])/(os.environ['SIDE']+'.ids')).write_text(json.dumps(ids))
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding, Qwen2ForCausalLM
from transformers import AutoConfig
cfg=AutoConfig.from_pretrained(str(offline.model),local_files_only=True)
def probe():
 r=Qwen2RotaryEmbedding(config=cfg,device='cpu')
 return hashlib.sha256(r.inv_freq.detach().float().cpu().numpy().tobytes()).hexdigest()
print('default',probe())
if os.environ['SIDE']=='candidate':
 import jittor as jt
 assert issubclass(torch.Tensor,jt.Var) and hasattr(jt.nn,'rms_norm')

else:assert 'jittor' not in sys.modules
print('rotary',probe())
print('ready',os.environ['SIDE'])
