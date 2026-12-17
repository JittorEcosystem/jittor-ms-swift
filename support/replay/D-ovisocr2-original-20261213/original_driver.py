"""Run the original OvisOCR2 node with byte-identical OCR media from its HTTPS URL."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import requests

URL = 'http://modelscope-open.oss-cn-hangzhou.aliyuncs.com/images/ocr.png'
SHA256 = 'a97f145cb72209768efafc67d894531f7494d91a34752b9c2856f191085b8a69'
out = Path(os.environ['F_OVISOCR2_OUT'])
nodeid = os.environ['F_OVISOCR2_NODEID']
media = Path(os.environ['F_OVISOCR2_MEDIA'])
payload = media.read_bytes()
assert len(payload) == 626604 and hashlib.sha256(payload).hexdigest() == SHA256

original_get = requests.Session.get
hits = []


def exact_media_get(self, url, *args, **kwargs):
    if url != URL:
        return original_get(self, url, *args, **kwargs)
    response = requests.Response()
    response.status_code = 200
    response.url = URL
    response.headers['Content-Type'] = 'image/png'
    response.headers['Content-Length'] = str(len(payload))
    response._content = payload
    hits.append({'url': URL, 'size': len(payload), 'sha256': SHA256})
    return response


requests.Session.get = exact_media_get
receipt = {
    'nodeid': nodeid,
    'job_id': os.environ.get('SLURM_JOB_ID'),
    'step_id': os.environ.get('SLURM_STEP_ID'),
    'node': os.uname().nodename,
    'slurm_job_gpus': os.environ.get('SLURM_JOB_GPUS'),
    'slurm_step_gpus': os.environ.get('SLURM_STEP_GPUS'),
    'original_media_url': URL,
    'media_sha256': SHA256,
}
def device_snapshot():
    p = subprocess.run(['nvidia-smi', '--query-gpu=index,name,uuid,memory.total,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True)
    return {'exit_code': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}

receipt['device_before'] = device_snapshot()
try:
    receipt['pytest_exit_code'] = int(pytest.main([
        '-q', '-s', '--junitxml=' + str(out / 'jittor-junit.xml'), nodeid]))
except BaseException as exc:
    receipt['pytest_exception'] = repr(exc)
    receipt['pytest_exit_code'] = 99
finally:
    requests.Session.get = original_get
receipt['device_after'] = device_snapshot()
receipt['media_fetches'] = hits
try:
    import torch

    receipt['torch_file'] = str(Path(torch.__file__).resolve())
    receipt['torch_version'] = torch.__version__
    receipt['device_count'] = torch.cuda.device_count()
    receipt['devices'] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    receipt['peak_allocated_bytes'] = [torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]
    receipt['peak_reserved_bytes'] = [torch.cuda.max_memory_reserved(i) for i in range(torch.cuda.device_count())]
except BaseException as exc:
    receipt['device_receipt_error'] = repr(exc)
(out / 'runtime-receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
sys.exit(receipt['pytest_exit_code'])
