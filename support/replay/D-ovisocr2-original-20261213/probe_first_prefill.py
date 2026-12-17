"""Observe the exact original OvisOCR2 input, stopping after one prefill."""
import csv
import functools
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess

import numpy as np
import torch
import jittor as jt
from install_torch_checks import install
install()
from jittor.nn.backends import cudnn
from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling

assert hasattr(torch, '_torch_compat_install_context') and torch.cuda.device_count()==1
cudnn.channels_last_filters=False
out=Path(os.environ['F_OVISOCR2_OUT'])
out.mkdir()
assets=json.loads(Path(__file__).with_name('assets-reverified.json').read_text())
reference=Path(assets['first_native_logits']).parent
refs={}
state={}
restores=[]
class CapturedOriginalPrefill(Exception): pass

def trace(cls,label):
    original=cls.forward
    @functools.wraps(original)
    def wrapper(self,*args,**kwargs):
        first=label+'-output' not in refs
        if first:
            value=args[0] if args else kwargs.get('hidden_states')
            if torch.is_tensor(value): refs[label+'-input']=value
        result=original(self,*args,**kwargs)
        if first:
            value=result[0] if isinstance(result,(tuple,list)) else result
            if torch.is_tensor(value): refs[label+'-output']=value
            if hasattr(self,'proj') and hasattr(self.proj,'weight'):
                state['patch_weight_dtype']=str(self.proj.weight.dtype)
            if hasattr(self,'inv_freq'): refs[label+'-inv_freq']=self.inv_freq
        return result
    cls.forward=wrapper
    restores.append((cls,original))

trace(modeling.Qwen3_5VisionPatchEmbed,'vision-patch')
trace(modeling.Qwen3_5VisionBlock,'vision-block0')
if hasattr(modeling,'Qwen3_5VisionRotaryEmbedding'):
    trace(modeling.Qwen3_5VisionRotaryEmbedding,'vision-rotary')
original=modeling.Qwen3_5ForConditionalGeneration.forward
@functools.wraps(original)
def forward(self,*args,**kwargs):
    for key in ['pixel_values','input_ids','image_grid_thw']:
        if torch.is_tensor(kwargs.get(key)): refs['model-'+key]=kwargs[key]
    result=original(self,*args,**kwargs)
    refs['first-logits']=result.logits[..., -1, :]
    state['captured']=True
    state['parameter_devices']={}
    state['parameter_dtypes']={}
    for _,value in self.named_parameters():
        key=str(value.device);state['parameter_devices'][key]=state['parameter_devices'].get(key,0)+1
        key=str(value.dtype);state['parameter_dtypes'][key]=state['parameter_dtypes'].get(key,0)+1
    raise CapturedOriginalPrefill('Intentional read-only stop;not an official pass')
modeling.Qwen3_5ForConditionalGeneration.forward=forward
restores.append((modeling.Qwen3_5ForConditionalGeneration,original))
driver_exit=None
try:
    runpy.run_path(os.environ['D_OVIS_ORIGINAL_DRIVER'],run_name='__main__')
except SystemExit as error:
    driver_exit=int(error.code or 0)
finally:
    for cls,fn in restores: cls.forward=fn
assert state.get('captured'), 'Original prefill did not reach the observation boundary'
assert set(state['parameter_devices'])=={'cuda:0'}
assert state['patch_weight_dtype']=='torch.bfloat16'

def array(tensor): return np.asarray(tensor.detach().float().cpu().numpy(),dtype=np.float32)
records=[]
mapping={
    'model-pixel_values':'model_pixel_values',
    'vision-patch-input':'vision_patch_input',
    'vision-patch-output':'vision_patch_output',
    'vision-block0-input':'vision_block0_input',
    'vision-block0-output':'vision_block0_output',
    'first-logits':'first_step_logits',
}
for label,tensor in refs.items():
    value=array(tensor)
    row={'stage':label,'shape':list(value.shape),'source_dtype':str(tensor.dtype),
         'values_sha256':hashlib.sha256(value.tobytes()).hexdigest()}
    if label in mapping:
        reference_path=reference/(mapping[label]+'.npy')
        assert hashlib.sha256(reference_path.read_bytes()).hexdigest()==assets['native_reference_array_sha256'][label]
        native=np.load(reference_path,allow_pickle=False)
        assert native.shape==value.shape,(label,native.shape,value.shape)
        delta=np.abs(value-native)
        row.update(different=int(np.count_nonzero(delta)),max_abs=float(delta.max()))
    np.save(out/(label+'.npy'),value,allow_pickle=False)
    records.append(row)
ids=array(refs['model-input_ids']).astype(np.int64).reshape(-1).tolist()
assert ids==assets['native_original_input_ids'] and len(ids)==933
logits=array(refs['first-logits']).reshape(-1,248320)[-1]
top=np.argpartition(logits,-8)[-8:];top=top[np.argsort(logits[top])[::-1]]
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader'],text=True)
uuids={row[1].strip() for row in csv.reader(apps.splitlines()) if int(row[0].strip())==os.getpid()}
assert len(uuids)==1
report=dict(step=os.environ['SLURM_JOB_ID']+'.'+os.environ['SLURM_STEP_ID'],actual_gpus=1,
            GPU_UUID=uuids.pop(),device=torch.cuda.get_device_name(0),diagnostic_only=True,
            official_acceptance_credit=False,original_max_tokens=4096,
            actual_input_tokens=len(ids),input_ids_exact_native=True,
            intentional_stop_after_original_prefill=True,diagnostic_pytest_exit=driver_exit,
            records=records,first_token_top8=[[int(i),float(logits[i])] for i in top],
            expected_native_token=assets['expected_first_generated_id'],fallback=jt.core.backend_fallback_count(),
            parameter_devices=state['parameter_devices'],parameter_dtypes=state['parameter_dtypes'],
            patch_weight_dtype=state['patch_weight_dtype'],source_core=os.environ['JITTOR_SOURCE_ROOT'])
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='records'}))
assert report['fallback']==0
assert report['first_token_top8'][0][0]==report['expected_native_token'], 'First token mismatch;diagnose before full original'
