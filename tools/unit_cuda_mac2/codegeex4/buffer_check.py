import hashlib, json, os
from pathlib import Path
import offline, torch
assert os.environ['CUDA_VISIBLE_DEVICES']==''
offline.install()
from transformers.dynamic_module_utils import get_class_from_dynamic_module
cls=get_class_from_dynamic_module('modeling_chatglm.RotaryEmbedding',str(offline.model),local_files_only=True)
ref=json.loads(Path('312408.0/state.json').read_bytes())['buffer:transformer.rotary_pos_emb.inv_freq']
def fingerprint(t):
    a=t.detach().float().cpu().numpy()
    return [str(t.dtype).split('.')[-1],list(a.shape),hashlib.sha256(a.tobytes()).hexdigest()]
ratio=json.loads((offline.model/'config.json').read_bytes()).get('rope_ratio',1)
m=cls(64,rope_ratio=ratio,dtype=torch.bfloat16)
import struct,numpy as np
with next(offline.model.glob('model-00001*.safetensors')).open('rb') as f:
    n=struct.unpack('<Q',f.read(8))[0]
    t=json.loads(f.read(n))['transformer.rotary_pos_emb.inv_freq']
    assert t['dtype']=='BF16' and t['shape']==[32]
    a,b=t['data_offsets']
    f.seek(8+n+a)
    values=(np.frombuffer(f.read(b-a),dtype='<u2').astype('<u4')<<16).view('<f4')
m.register_buffer('inv_freq',torch.from_numpy(values).to(dtype=m.inv_freq.dtype))
old=fingerprint(m.inv_freq)
assert old==json.loads(Path('312409.0/state.json').read_bytes())['buffer:transformer.rotary_pos_emb.inv_freq']
cache=fingerprint(m(256))
m.register_buffer('inv_freq',m.inv_freq.to(dtype=torch.bfloat16))
new=fingerprint(m.inv_freq)
print(old,new,ref,cache)
assert old[1:]==ref[1:] and new==ref and cache==fingerprint(m(256))
print('loaded buffer and unchanged cache verified')
