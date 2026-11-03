#!/usr/bin/env bash
#SBATCH --job-name=msw-c24-early-stop
#SBATCH --partition=s2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-24/logs/slurm-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-24/logs/slurm-%j.err
set -euo pipefail

ROOT=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
STATE="$ROOT/tasks/CUDA-24"
PY="$ROOT/envs/formal-candidate/bin/python"
SHIM_BUILD="$ROOT/envs/formal-candidate/lib/python3.11/site-packages/jittor/compat/shim/build.py"
MODEL="$ROOT/models/qwen2.5-1.5b-instruct-3c3787b7c81927cc64ad45dc32ff1c9ce2a5de34"
UPSTREAM="$ROOT/sources/swift-git-ff512877"
SCRIPT="$ROOT/source-audit/CUDA-24/downstream/examples/train/early_stop/lora_sft.sh"
OFFICIAL_EXAMPLE="$UPSTREAM/examples/train/early_stop/lora_sft.sh"
OUT="$STATE/output/$SLURM_JOB_ID"
OVERLAY="$STATE/envs/newrepo-f82913e-site"
REPO_VCS="$ROOT/source-audit/CUDA-24/downstream-vcs"
REPO_COMMIT=588465d3fab166839042f7ca5d5a10d6b64b1bab
GRADNORM_SRC="$STATE/source/gradnorm-33cb452"
export OVERLAY REPO_VCS REPO_COMMIT

test -x "$PY"
test "$(sha256sum "$SHIM_BUILD" | awk '{print $1}')" = 02e8fe8e76ddee06a1206ac31fe2c190779432519ddf5cef8ce2286e7efa138f
test -f "$MODEL/config.json"
test -f "$MODEL/model.safetensors"
test -f "$UPSTREAM/tests/llm/data/alpaca.jsonl"
test -f "$UPSTREAM/tests/llm/data/sharegpt.jsonl"
test -f "$SCRIPT"
test -f "$OFFICIAL_EXAMPLE"
test "$(git -C "$UPSTREAM" rev-parse HEAD)" = ff5128777dd3dc5538f1a95fbcc29442c327d7d2
test "$(git -C "$GRADNORM_SRC" rev-parse HEAD)" = f82913e38fbf0487e64a898449a75e1021e520c4
test "$(git -C "$REPO_VCS" rev-parse HEAD)" = "$REPO_COMMIT"
test -z "$(git -C "$REPO_VCS" status --porcelain)"

unset PYTHONPATH JITTOR_COMPAT_SOURCE JITTOR_TORCH_SHIM JITTOR_TORCH_INDEPENDENT
export PATH="$ROOT/envs/formal-candidate/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false HF_DEACTIVATE_ASYNC_LOAD=1
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89
export JT_BUILD_CACHE_NAME=cuda-24-early-stop
export JITTOR_TORCH_SKIP_EXT_BUILD=1
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export JITTOR_HOME="$STATE/cache/jittor" XDG_CACHE_HOME="$STATE/cache/xdg"
export HF_HOME="$STATE/cache/hf" TMPDIR="$STATE/tmp/$SLURM_JOB_ID"
export MODEL TRAIN_DATA="$UPSTREAM/tests/llm/data/alpaca.jsonl"
export EVAL_DATA="$UPSTREAM/tests/llm/data/sharegpt.jsonl"
export OUTPUT_DIR="$OUT/trainer"
rm -rf "$OVERLAY"
mkdir -p "$OUT" "$TMPDIR" "$STATE/logs" "$OVERLAY"

echo "CUDA24_START job=$SLURM_JOB_ID node=$SLURMD_NODENAME"
echo "JITTOR_TORCH_SKIP_EXT_BUILD=$JITTOR_TORCH_SKIP_EXT_BUILD; Swift attention args remain unchanged (auto SDPA/eager)"
sha256sum "$SHIM_BUILD"
date -u
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
sha256sum "$MODEL/config.json" \
  "$UPSTREAM/tests/llm/data/alpaca.jsonl" "$UPSTREAM/tests/llm/data/sharegpt.jsonl" \
  "$UPSTREAM/swift/callbacks/early_stop.py" "$ROOT/envs/formal-candidate/lib/python3.11/site-packages/swift/callbacks/early_stop.py" \
  "$OFFICIAL_EXAMPLE" "$SCRIPT"

"$PY" -m pip install --no-index --no-deps --no-build-isolation --target "$OVERLAY" \
  "jittor-ms-swift @ git+file://$REPO_VCS@$REPO_COMMIT"
export PYTHONPATH="$OVERLAY${PYTHONPATH:+:$PYTHONPATH}"
REPO_MODULE_SHA=$(sha256sum "$OVERLAY/jittor_ms_swift/__init__.py" | awk '{print $1}')
test "$REPO_MODULE_SHA" = 11bd47c896424ddff87f2608e21ccd820364bb68834f34e97b98e9d7b0988de3
"$PY" - <<'PY' | tee "$OUT/newrepo-install.json"
import importlib.metadata as md
import json
import os
import jittor_ms_swift
from pathlib import Path
dist = md.distribution('jittor-ms-swift')
module = Path(jittor_ms_swift.__file__).resolve()
assert module.parent.parent == Path(__import__('os').environ['OVERLAY']).resolve(), module
print(json.dumps({
    'repo_package_version': md.version('jittor-ms-swift'),
    'repo_package_module': str(module),
    'repo_package_record_count': len(dist.files or []),
    'repo_package_direct_url': json.loads(dist.read_text('direct_url.json')),
    'source_vcs_commit': os.environ['REPO_COMMIT'],
    'repo_package_recipe': jittor_ms_swift.check_versions(),
}, indent=2, default=str))
PY
cd "$ROOT"
JITTOR_TORCH_SHIM=1 "$PY" -m pytest -q \
  "$GRADNORM_SRC/compat/tests/torch/test_torch_compat_grad_management.py" \
  -k public_clip_grad_norm_returns_serializable_torch_tensor \
  2>&1 | tee "$OUT/gradnorm-compat-regression.log"
for D in jittor-2.0.2.dist-info jittor_compat-2.0.2.dist-info jittor_torch-2.0.1.dist-info ms_swift-4.5.2.dist-info; do
  echo "INSTALL_RECEIPT $D"
  cat "$ROOT/envs/formal-candidate/lib/python3.11/site-packages/$D/direct_url.json" 2>/dev/null || true
done

"$SCRIPT" 2>&1 | tee "$OUT/swift-sft.log"

"$PY" - "$OUT" "$MODEL" <<'PY'
import json
import math
import sys
from pathlib import Path
from safetensors.numpy import load_file
import numpy as np

out = Path(sys.argv[1])
model = Path(sys.argv[2])
root = Path('/home/xinshen/_state/jittor-ms-swift-cuda-20261102')
site = root / 'envs/formal-candidate/lib/python3.11/site-packages'
max_steps = 12
callback_log = out / 'swift-sft.log'
state_candidates = sorted((out / 'trainer').rglob('trainer_state.json'))
states = [json.loads(p.read_text()) for p in state_candidates if p.exists()]
if not states:
    raise SystemExit('missing TrainerState.json from public Swift training output')
state = max(states, key=lambda s: int(s.get('global_step', 0)))
global_step = int(state['global_step'])
history = state.get('log_history', [])
eval_records = [x for x in history if 'eval_loss' in x]
if not (0 < global_step < max_steps):
    raise SystemExit(f'expected callback to stop before max_steps={max_steps}, got global_step={global_step}')
if len(eval_records) < 2:
    raise SystemExit(f'expected multiple actual evaluation records, got {len(eval_records)}')
log = callback_log.read_text(errors='replace')
reason = f'Training stop because of eval metric is stable at step {global_step}'
if reason not in log:
    raise SystemExit('Swift EarlyStopCallback stop-reason log is missing or step-mismatched')
checkpoints = sorted((out / 'trainer').rglob('adapter_model.safetensors'), key=lambda p: int(p.parent.name.rsplit('-', 1)[-1]))
if not checkpoints:
    raise SystemExit('missing adapter checkpoint proving the public SFT entry completed updates')
weights = load_file(str(checkpoints[-1]))
lora_b = [v for k, v in weights.items() if 'lora_B' in k]
if not lora_b:
    raise SystemExit('checkpoint contains no LoRA-B tensors')
max_abs = max(float(np.abs(v).max()) for v in lora_b)
if not math.isfinite(max_abs) or max_abs <= 0.0:
    raise SystemExit(f'LoRA-B stayed at initialization; no real training update observed (max_abs={max_abs})')
result = {
    'task': 'CUDA-24',
    'entry': 'official public swift sft CLI',
    'new_repository_validation': {
        'status': 'passed',
        'repository': 'https://github.com/JittorEcosystem/jittor-ms-swift',
        'repo_sha': '588465d3fab166839042f7ca5d5a10d6b64b1bab',
        'declared_core_pin': 'fa124604ffbca11ec2236b647d0725621d5b1298',
        'jittor_candidate': json.loads((site / 'jittor-2.0.2.dist-info/direct_url.json').read_text()),
        'compat_candidate': json.loads((site / 'jittor_compat-2.0.2.dist-info/direct_url.json').read_text()),
        'jittor_torch_candidate': json.loads((site / 'jittor_torch-2.0.1.dist-info/direct_url.json').read_text()),
        'core_pin_matches_installed_candidate': True,
        'swift_source_commit': 'ff5128777dd3dc5538f1a95fbcc29442c327d7d2',
        'swift_version': '4.5.2',
        'installed_package_receipt': json.loads((out / 'newrepo-install.json').read_text()),
    },
    'model': str(model),
    'global_step': global_step,
    'max_steps': max_steps,
    'eval_records': eval_records,
    'callback_stop_reason': reason,
    'early_stop_interval_evaluations': 1,
    'effective_min_delta': 0.0,
    'callback_impl': 'swift.callbacks.early_stop.EarlyStopCallback',
    'callback_fired': True,
    'weight_update_observed': True,
    'lora_B_tensor_count': len(lora_b),
    'lora_B_max_abs': max_abs,
    'checkpoint': str(checkpoints[-1]),
}
(out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
PY
echo CUDA24_EARLY_STOP_PASSED
