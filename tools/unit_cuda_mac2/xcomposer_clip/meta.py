import torch,sys,json,os
from transformers.modeling_utils import load_state_dict
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
audit=json.loads(Path('audit.json').read_text())
state=load_state_dict('model.safetensors',map_location='meta',weights_only=True)
assert state.keys()==audit.keys()
for k,t in state.items():
 assert list(t.shape)==audit[k][1] and str(t.dtype)==audit[k][0],(k,t.dtype,t.shape)
print('metadata keys, shapes, dtypes',len(state),set(str(t.device) for t in state.values()))
