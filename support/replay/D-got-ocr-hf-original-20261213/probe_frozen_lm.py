"""Read-only LM diagnosis with exact original Native injected inputs."""
import csv
import functools
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from swift.infer_engine import TransformersEngine, RequestConfig

native = os.environ.get('D_GOT_NATIVE') == '1'
if native:
    assert not hasattr(torch, '_torch_compat_install_context')
    assert torch.__version__ == '2.13.0+cu130'
    assert torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
    assert 'jittor' not in sys.modules
else:
    import jittor as jt
    from install_torch_checks import install
    install()
    assert hasattr(torch, '_torch_compat_install_context')

out = Path(os.environ['F_GOT_OCR_HF_OUT'])
out.mkdir()
assets = json.loads(Path(__file__).with_name('frozen-assets.json').read_text())
for item in assets['files'].values():
    assert hashlib.sha256(Path(item['path']).read_bytes()).hexdigest() == item['sha256']
assert torch.cuda.device_count() == 1
torch.zeros(1, device='cuda').cpu().numpy()
apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid', '--format=csv,noheader'], text=True)
uuids = {row[1].strip() for row in csv.reader(apps.splitlines()) if int(row[0].strip()) == os.getpid()}
assert len(uuids) == 1
receipt = dict(step=os.environ['SLURM_JOB_ID']+'.'+os.environ['SLURM_STEP_ID'],
               actual_gpus=1, gpu_uuid=uuids.pop(), native=native,
               device=torch.cuda.get_device_name(0), diagnostic_only=True,
               official_acceptance_credit=False, core_unchanged_from_confirmed_r13=True)
(out/'gpu-preflight.json').write_text(json.dumps(receipt, indent=2)+'\n')
if not native:
    from jittor.nn.backends import cudnn as backend
    backend.channels_last_filters = False
engine = TransformersEngine('stepfun-ai/GOT-OCR-2.0-hf')
body = engine.model.model
lm = body.language_model
values = {}
restores = []
def observe(module, name):
    fn = module.forward
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        value = args[0] if args else kwargs.get('hidden_states')
        if torch.is_tensor(value): values[name+'-input'] = value
        result = fn(*args, **kwargs)
        result_tensor = result[0] if isinstance(result, (tuple, list)) else result
        if torch.is_tensor(result_tensor): values[name+'-output'] = result_tensor
        return result
    module.forward = wrapper
    restores.append((module, fn))

for i, layer in enumerate(lm.layers): observe(layer, 'LM-layer-%02d' % i)
for name in ['input_layernorm', 'self_attn', 'post_attention_layernorm', 'mlp']:
    observe(getattr(lm.layers[0], name), 'LM-layer00-'+name)
for name in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
    observe(getattr(lm.layers[0].self_attn, name), 'LM-layer00-'+name)
for name in ['gate_proj', 'up_proj', 'down_proj', 'act_fn']:
    module = getattr(lm.layers[0].mlp, name)
    assert callable(module.forward), name
    observe(module, 'LM-layer00-'+name)
observe(lm.norm, 'LM-final-norm')
rotary = lm.rotary_emb.forward
@functools.wraps(rotary)
def traced_rotary(*args, **kwargs):
    result = rotary(*args, **kwargs)
    values['rotary-cos'] = result[0]
    values['rotary-sin'] = result[1]
    return result
lm.rotary_emb.forward = traced_rotary
sdpa = torch.nn.functional.scaled_dot_product_attention
sdpa_metadata = []
def traced_sdpa(*args, **kwargs):
    call = len(sdpa_metadata)
    row = {key:str(value) for key,value in kwargs.items() if not torch.is_tensor(value)}
    row['call'] = call
    sdpa_metadata.append(row)
    if call == 0:
        for i, name in enumerate(['query','key','value','mask']):
            value = args[i] if i < len(args) else kwargs.get(name if name!='mask' else 'attn_mask')
            if torch.is_tensor(value): values['sdpa-'+name] = value
    result = sdpa(*args, **kwargs)
    if call == 0: values['sdpa-output'] = result
    return result
torch.nn.functional.scaled_dot_product_attention = traced_sdpa

def input_tensor(name, dtype):
    array = np.load(assets['files'][name]['path'], allow_pickle=False)
    return torch.from_numpy(array).to(device='cuda:0', dtype=dtype)
embeds = input_tensor('LM-call-inputs_embeds', torch.bfloat16)
mask = input_tensor('LM-call-attention_mask', torch.int64)
positions = input_tensor('LM-call-position_ids', torch.int64)
with torch.no_grad():
    result = lm(inputs_embeds=embeds, attention_mask=mask, position_ids=positions,
                use_cache=True, return_dict=True)
    hidden = result.last_hidden_state
    logits = engine.model.lm_head(hidden[:, -1:, :])
values['LM-output'] = hidden
values['first-forward-logits'] = logits
torch.nn.functional.scaled_dot_product_attention = sdpa
lm.rotary_emb.forward = rotary
for module, fn in restores: module.forward = fn

records = []
reference = os.environ.get('D_GOT_LAYER_REFERENCE')
def array(tensor): return np.asarray(tensor.detach().float().cpu().numpy(),dtype=np.float32)
def compare(value, expected):
    assert value.shape == expected.shape
    delta = np.abs(value-expected)
    return dict(different=int(np.count_nonzero(delta)), max_abs=float(delta.max()))
for name, tensor in values.items():
    value = array(tensor)
    np.save(out/(name+'.npy'), value, allow_pickle=False)
    row = dict(stage=name,shape=list(value.shape),values_sha256=hashlib.sha256(value.tobytes()).hexdigest())
    if reference:
        row.update(compare(value,np.load(Path(reference)/(name+'.npy'),allow_pickle=False)))
    elif name.startswith('LM-layer-') or name.startswith('LM-layer00-') or name.startswith('LM-final-norm') or name=='first-forward-logits':
        prior=Path(assets['original_native_reference'])/(name+'.npy')
        if prior.exists(): row['same_original_native_prefill'] = compare(value,np.load(prior,allow_pickle=False))
    records.append(row)
last=array(logits).reshape(-1,151860)[-1]
top=np.argpartition(last,-8)[-8:];top=top[np.argsort(last[top])[::-1]]
receipt.update(records=records,first_token_top8=[[int(i),float(last[i])] for i in top],
               sdpa_calls=sdpa_metadata,observed=True,fallback=0 if native else jt.core.backend_fallback_count())
if native:
    assert receipt['first_token_top8'][0] == [102335,21.5]
    assert all(row['same_original_native_prefill']['different']==0 for row in records if 'same_original_native_prefill' in row)
(out/'report.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
assert receipt['fallback'] == 0
