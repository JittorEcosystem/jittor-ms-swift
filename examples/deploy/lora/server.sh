#!/usr/bin/env bash
set -euo pipefail

: "${CUDA20_MODEL_PATH:?Set CUDA20_MODEL_PATH to the existing base-model directory.}"
: "${CUDA20_ADAPTER_NAME:=lora1}"
: "${CUDA20_ADAPTER_PATH:?Set CUDA20_ADAPTER_PATH to a Swift/PEFT LoRA adapter directory.}"
: "${CUDA20_SERVER_RESULT:=server-runtime.json}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export JITTOR_TORCH_SHIM=1
export CUDA20_SERVER_RESULT
python_bin="${CUDA20_PYTHON:-python3}"

exec "$python_bin" -u - --host "${CUDA20_HOST:-127.0.0.1}" --port "${CUDA20_PORT:-18020}" \
    --model "$CUDA20_MODEL_PATH" \
    --model_type "${CUDA20_MODEL_TYPE:-llama}" \
    --template "${CUDA20_TEMPLATE:-llama}" \
    --adapters "$CUDA20_ADAPTER_NAME=$CUDA20_ADAPTER_PATH" \
    --infer_backend transformers \
    --torch_dtype float32 \
    --max_new_tokens "${CUDA20_MAX_NEW_TOKENS:-16}" <<'PY'
import json
import os
import jittor as jt
import torch
from swift.pipelines.infer.deploy import deploy_main

before = int(jt.core.backend_fallback_count())
try:
    with jt.runtime.scope(use_cuda=1, backend_fallback='error'):
        deploy_main()
finally:
    jt.sync_all()
    after = int(jt.core.backend_fallback_count())
    report = {
        'model_path': os.environ['CUDA20_MODEL_PATH'],
        'model_type': os.getenv('CUDA20_MODEL_TYPE', 'llama'),
        'template_type': os.getenv('CUDA20_TEMPLATE', 'llama'),
        'adapter_name': os.environ['CUDA20_ADAPTER_NAME'],
        'adapter_path': os.environ['CUDA20_ADAPTER_PATH'],
        'backend': 'transformers+jittor-torch-shim',
        'job_id': os.getenv('SLURM_JOB_ID'),
        'node': os.getenv('SLURMD_NODENAME') or os.getenv('HOSTNAME'),
        'hardware': torch.cuda.get_device_name(),
        'fallback_before': before,
        'fallback_after': after,
    }
    with open(os.environ['CUDA20_SERVER_RESULT'], 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write('\n')
    if after != before:
        raise RuntimeError(f'Jittor backend fallback count changed: {before} -> {after}')
PY
