"""Run the unchanged original via the exact-media driver, observing outputs only."""
import json
import os
from pathlib import Path
import runpy
import tarfile
import hashlib
import torch
import jittor as jt
from install_torch_checks import install
install()
from swift.infer_engine import TransformersEngine

assert hasattr(torch, '_torch_compat_install_context')
out = Path(os.environ['F_GOT_OCR_HF_OUT'])
from jittor.nn.backends import cudnn as backend
backend.channels_last_filters = False
import importlib
lt_helper=importlib.import_module('jittor.backends.cuda.kernels.cublas.lt_linear_cuda')
assert Path(lt_helper.__file__).resolve()==Path(os.environ['JITTOR_SOURCE_ROOT'])/'backends/cuda/kernels/cublas/lt_linear_cuda.py'
assert hashlib.sha256(Path(lt_helper.__file__).read_bytes()).hexdigest()=='4950e0c20728b351f6943a1e8dbcf7c4ecc0fc75bf54101681f5a9231eb56db5'

original = TransformersEngine.infer
calls = []

def observed(self, *args, **kwargs):
    result = original(self, *args, **kwargs)
    values = [r.choices[0].message.content for r in result]
    devices = {}
    dtypes = {}
    for name, value in self.model.named_parameters():
        devices[str(value.device)] = devices.get(str(value.device), 0) + 1
        dtypes[str(value.dtype)] = dtypes.get(str(value.dtype), 0) + 1
    calls.append(dict(responses=values, parameter_devices=devices, parameter_dtypes=dtypes))
    (out/'observed-outputs.json').write_text(json.dumps(calls, ensure_ascii=False, indent=2)+'\n')
    assert set(devices) == {'cuda:0'}, devices
    assert set(dtypes) == {'torch.bfloat16'}, dtypes
    return result

TransformersEngine.infer = observed
code = 99
try:
    runpy.run_path(os.environ['D_GOT_ORIGINAL_DRIVER'], run_name='__main__')
except SystemExit as exc:
    code = int(exc.code or 0)
finally:
    TransformersEngine.infer = original
    receipt = dict(step=os.environ['SLURM_JOB_ID']+'.'+os.environ['SLURM_STEP_ID'],
                   pytest_exit=code, actual_gpus=torch.cuda.device_count(),
                   device=torch.cuda.get_device_name(0), calls=calls,
                   fallback=jt.core.backend_fallback_count(),
                   channels_last_filters=backend.channels_last_filters, private_core_change="confirmed strict BF16 Lt plus implicit meta factory and ordered context restoration", lt_helper_file=lt_helper.__file__)
    (out/'D-terminal-observation.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n')
    # Preserve stable compiled products before Slurm removes the private /tmp.
    try:
        root = Path(os.environ['JITTOR_HOME']).parent
        archive = out/'compiled-runtime-cache.tar.gz'
        def keep(info):
            parts = Path(info.name).parts
            if any(part == 'tmp' or '.tmp.' in part or part.endswith('.lock') for part in parts):
                return None
            return info
        with tarfile.open(archive, 'w:gz') as tf:
            for name in ('jit', 'torch', 'runtime', 'home', 'shim'):
                tf.add(root/name, arcname=root.name+'/'+name, recursive=True, filter=keep)
        (out/'compiled-runtime-cache.json').write_text(json.dumps(dict(
            sha256=hashlib.sha256(archive.read_bytes()).hexdigest(), bytes=archive.stat().st_size,
            original_prefix=str(root), cache_keys_not_renamed=True,
            GPU_used_by_archive=0, optional_cache_only=True), indent=2)+'\n')
    except Exception as cache_error:
        print('Optional compiled-cache preservation failed:', repr(cache_error), flush=True)

if code == 0:
    assert calls and jt.core.backend_fallback_count() == 0
raise SystemExit(code)
