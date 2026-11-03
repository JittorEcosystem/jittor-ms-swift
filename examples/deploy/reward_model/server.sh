# Bootstrap Jittor before Swift, then call the same upstream deploy_main API.
# The default model remains the upstream ModelScope ID; a task-local snapshot
# can be selected with CUDA18_MODEL_PATH for reproducible offline execution.
MODEL_PATH="${CUDA18_MODEL_PATH:-Shanghai_AI_Laboratory/internlm2-1_8b-reward}"
CUDA18_SERVER_RESULT="${CUDA18_SERVER_RESULT:-server-runtime.json}" \
CUDA_VISIBLE_DEVICES=0 JITTOR_TORCH_SHIM=1 exec python - --host 0.0.0.0 --port 8000 \
    --model "$MODEL_PATH" \
    --infer_backend transformers <<'PY'
import json
import os
import jittor as jt
import sys
from swift.pipelines.infer.deploy import deploy_main

before = int(jt.core.backend_fallback_count())
try:
    with jt.runtime.scope(use_cuda=1, backend_fallback='error'):
        deploy_main()
finally:
    jt.sync_all()
    after = int(jt.core.backend_fallback_count())
    import torch
    report = {
        'model_path': os.environ.get('CUDA18_MODEL_PATH', 'Shanghai_AI_Laboratory/internlm2-1_8b-reward'),
        'job_id': os.environ.get('SLURM_JOB_ID'),
        'node': os.environ.get('SLURMD_NODENAME'),
        'hardware': torch.cuda.get_device_name(),
        'fallback_before': before,
        'fallback_after': after,
    }
    with open(os.environ['CUDA18_SERVER_RESULT'], 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write('\n')
    if after != before:
        raise RuntimeError('A backend fallback occurred while serving reward requests.')
PY
