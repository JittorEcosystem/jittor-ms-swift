"""Run the unmodified original case;observe real model outputs and placement."""
import csv
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess

import torch
import jittor as jt
from install_torch_checks import install
install()
from jittor.nn.backends import cudnn
from swift.infer_engine import TransformersEngine

assert hasattr(torch,'_torch_compat_install_context')
cudnn.channels_last_filters=False
out=Path(os.environ['F_OVISOCR2_OUT'])
out.mkdir()
original=TransformersEngine.infer
calls=[]
def observed(self,*args,**kwargs):
    result=original(self,*args,**kwargs)
    devices={};dtypes={}
    for _,value in self.model.named_parameters():
        key=str(value.device);devices[key]=devices.get(key,0)+1
        key=str(value.dtype);dtypes[key]=dtypes.get(key,0)+1
    calls.append(dict(responses=[x.choices[0].message.content for x in result],
                      parameter_devices=devices,parameter_dtypes=dtypes))
    (out/'observed-outputs.json').write_text(json.dumps(calls,ensure_ascii=False,indent=2)+'\n')
    assert set(devices)=={'cuda:0'}
    return result
TransformersEngine.infer=observed
code=99
try:
    runpy.run_path(os.environ['D_OVIS_ORIGINAL_DRIVER'],run_name='__main__')
except SystemExit as error:
    code=int(error.code or 0)
finally:
    TransformersEngine.infer=original
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader'],text=True)
    uuids={row[1].strip() for row in csv.reader(apps.splitlines()) if int(row[0].strip())==os.getpid()}
    assert len(uuids)==1
    report=dict(step=os.environ['SLURM_JOB_ID']+'.'+os.environ['SLURM_STEP_ID'],pytest_exit=code,
                actual_gpus=torch.cuda.device_count(),GPU_UUID=uuids.pop(),device=torch.cuda.get_device_name(0),
                calls=calls,fallback=jt.core.backend_fallback_count(),channels_last_filters=cudnn.channels_last_filters,
                source_core=os.environ['JITTOR_SOURCE_ROOT'],original_max_tokens=4096)
    (out/'D-terminal-observation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
if code==0:
    assert calls and jt.core.backend_fallback_count()==0
raise SystemExit(code)
