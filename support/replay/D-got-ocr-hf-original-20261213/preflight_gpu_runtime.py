"""Minimal CUDA13 runtime/device/memory preflight before private-core initialization."""
import argparse
import ctypes
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import re
import tarfile

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=False)
cuda = ctypes.CDLL(os.environ['CUDA_HOME'] + '/lib/libcudart.so.13')
count = ctypes.c_int()
assert cuda.cudaGetDeviceCount(ctypes.byref(count)) == 0 and count.value == 1
assert cuda.cudaSetDevice(0) == 0
free, total = ctypes.c_size_t(), ctypes.c_size_t()
assert cuda.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)) == 0
assert free.value >= 8 * 1024**3
apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid', '--format=csv,noheader'], text=True)
uuids = {row[1].strip() for row in csv.reader(apps.splitlines()) if int(row[0].strip()) == os.getpid()}
assert len(uuids) == 1, apps
uuid = uuids.pop()
device = subprocess.check_output(['nvidia-smi', '-i', uuid, '--query-gpu=index,uuid,name,memory.total', '--format=csv,noheader'], text=True).strip()
assert 'RTX 4090' in device
identity = dict(step=os.environ['SLURM_JOB_ID']+'.'+os.environ['SLURM_STEP_ID'],
                actual_gpus=1, gpu_uuid=uuid, nvidia_smi=device,
                free_bytes=free.value, total_bytes=total.value)
(a.out/'gpu-preflight.json').write_text(json.dumps(identity, indent=2)+'\n')

print(json.dumps(identity))
