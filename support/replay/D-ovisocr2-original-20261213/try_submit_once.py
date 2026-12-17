"""Idempotent submission; preserve every existing job and enforce GPU quota."""
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess

MIG = Path('/home/xinshen/_state/jittor-ms-swift-cuda-20261102/server-codex/migration-20261108')
META = MIG/'workers/support-unit-sol-d/evidence/ovisocr2-extra-20261213/r1-reuse-got-r17'
ASSIGNMENT = MIG/'board/d-extra-ovisocr2-20261213/assignment.json'
NAME = 'd-extra-ovisocr2-r1'

def atomic(path, obj):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj, indent=2)+'\n')
    temp.replace(path)

def command(args):
    return subprocess.check_output(args, text=True)

with (META/'submission.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    receipt = META/'submitted.json'
    if receipt.exists():
        print(receipt.read_text())
        raise SystemExit(0)
    claims=json.loads((MIG/'board/single-gpu-extra-claims-20261213.json').read_text())
    assert claims['nodes']['tests/test_align/test_template/test_vision.py::test_ovis_ocr2']['owner']=='D Mac'
    ids = command(['squeue', '-h', '-u', 'xinshen', '-o', '%i']).split()
    jobs = []
    for job_id in ids:
        line = command(['scontrol', 'show', 'job', job_id, '-o'])
        fields = dict(re.findall(r'(\w+)=(\S+)', line))
        command_path=Path(fields.get('Command',''))
        script=command_path.read_text(errors='replace') if command_path.is_file() else ''
        assert 'test_ovis_ocr2' not in script and 'ovisocr2' not in fields.get('JobName','').lower(), 'Same-node live job:'+job_id

        if fields.get('JobName') == NAME:
            raise RuntimeError('Existing same-name job without receipt: '+job_id)
        tres = dict(item.split('=', 1) for item in fields['ReqTRES'].split(',') if '=' in item)
        gpu = int(tres['gres/gpu']) if 'gres/gpu' in tres else sum(int(v) for k,v in tres.items() if k.startswith('gres/gpu:'))
        jobs.append(dict(job=job_id, name=fields.get('JobName'), state=fields.get('JobState'), GPUs=gpu))
    total = sum(row['GPUs'] for row in jobs)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    audit = dict(checked_utc=now, requested_GPU_total=total, limit=16, existing_jobs_preserved=jobs)
    atomic(META/'latest-quota-check.json', audit)
    status = json.loads(ASSIGNMENT.read_text())
    status.update(updated_utc=now, requested_gpu_total_at_gate=total,
                  offline_diagnostic=str(META/'offline-runtime-preflight.json'))
    if total >= 16:
        status.update(phase='ready_waiting_account_GPU_request_slot', remaining_blocker='GPU request quota16 fully reserved; existing jobs preserved')
        atomic(ASSIGNMENT, status)
        print(json.dumps(dict(action='waiting', **audit)))
        raise SystemExit(0)
    ready = json.loads((META/'submission-readiness.json').read_text())
    assert ready['ready'] and ready['CPU_import_and_original_collection_passed']
    assert json.loads((META/'offline-cuda13-link.json').read_text())['passed']
    for name, sha in ready['source_files'].items():
        assert hashlib.sha256((META/name).read_bytes()).hexdigest() == sha, name
    test = subprocess.run(['sbatch', '--test-only', str(META/'run_single_gpu.sbatch')], text=True, capture_output=True)
    (META/'latest-sbatch-test-only.log').write_text(test.stdout+test.stderr)
    if test.returncode:
        status.update(phase='scheduler_preflight_rejected', remaining_blocker=test.stderr.strip())
        atomic(ASSIGNMENT, status)
        print(json.dumps(dict(action='test_only_rejected', stderr=test.stderr)))
        raise SystemExit(0)
    submitted = command(['sbatch', '--parsable', str(META/'run_single_gpu.sbatch')]).strip()
    job = submitted.split(';')[0]
    assert job.isdigit(), submitted
    row = dict(job=job, requested_gpus=1, allocated_gpus=0, step=None,
               submitted_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               official_node_id=status['node_id'], raw_sbatch_output=submitted)
    atomic(receipt, row)
    status.update(phase='submitted', remaining_blocker=None, new_jobs=status.get('new_jobs', [])+[row])
    atomic(ASSIGNMENT, status)
    print(json.dumps(dict(action='submitted', **row)))
