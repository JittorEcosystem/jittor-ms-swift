#!/usr/bin/env bash
#SBATCH --job-name=cuda28-dft
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --nodelist=cscg-qh06
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:50:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-28/logs/train-%j.log

set -euo pipefail

ROOT=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-28
CONFIG="$ROOT/config"
VENV="$ROOT/venv"
SITE="$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
BASE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-21/venv
SHARED_SITE_BASE="$BASE/lib/python3.11/site-packages"
SHARED_SITE_FORMAL=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/envs/formal-candidate/lib/python3.11/site-packages
FORMAL=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/envs/formal-candidate
SWIFT_SOURCE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/sources/swift-git-ff512877
MODEL=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0.5B
DATASET=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261004-qwen2-sft-v4/train.jsonl
CACHE_ROOT="$ROOT/cache/jittor-f829-ff512-sm89"
CUDA_HOME=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux
OUTPUT="$ROOT/output/dft-public-full-traced2"
TRACE="$ROOT/logs/dft-dispatch.jsonl"
ORACLE="$ROOT/logs/fixed-logits-native.json"

test ! -e "$OUTPUT"
mkdir -p "$ROOT/logs" "$ROOT/ccache" "$CACHE_ROOT"
mkdir -p "$CACHE_ROOT/torch-shim" "$CACHE_ROOT/torch-runtime" "$CACHE_ROOT/xdg"
test "$(git -C "$ROOT/source/core" rev-parse HEAD)" = f82913e38fbf0487e64a898449a75e1021e520c4
test "$(git -C "$ROOT/source/downstream" rev-parse HEAD)" = ebc275bc18fab10c84df655c8c8bbb38bec73ccd
test "$(git -C "$SWIFT_SOURCE" rev-parse HEAD)" = ff5128777dd3dc5538f1a95fbcc29442c327d7d2
cp "$CONFIG/cuda28_dft_trace.py" "$SITE/sitecustomize.py"

export JITTOR_HOME="$CACHE_ROOT"
export JITTOR_TORCH_CACHE_ROOT="$CACHE_ROOT/torch-shim"
export JITTOR_TORCH_RUNTIME_ROOT="$CACHE_ROOT/torch-runtime"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export JT_BUILD_CACHE_NAME=cuda28-f829-qwen2-dft
export CCACHE_DIR="$ROOT/ccache"
export CUDA_HOME nvcc_path="$CUDA_HOME/bin/nvcc" PATH="$CUDA_HOME/bin:$PATH"
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89 MAX_JOBS=1
export use_cuda=1 use_parallel_op_compiler=0 use_mpi=0 backend_fallback=error
export JITTOR_TORCH_SHIM=1 JITTOR_TORCH_SKIP_EXT_BUILD=1
export PYTHONPATH="$SITE:$SHARED_SITE_BASE:$SHARED_SITE_FORMAL:$CONFIG"
export PATH="$VENV/bin:$PATH"

# Native Torch oracle on the same deterministic logits. It does not import the
# Jittor shim; candidate calculation and public SFT run below use the CUDA shim.
env -u JITTOR_TORCH_SHIM -u JITTOR_COMPAT_SOURCE \
  PYTHONPATH="$ROOT/native-torch:$SHARED_SITE_FORMAL:$CONFIG" \
  "$FORMAL/bin/python" -S "$CONFIG/cuda28_dft_loss_pair.py" native "$ORACLE" \
  > "$ROOT/logs/fixed-logits-native.log"

export CUDA28_DFT_TRACE="$TRACE"
export CUDA28_DFT_PHASE=fixed-loss-probe
set +e
"$VENV/bin/python" "$CONFIG/cuda28_dft_loss_pair.py" candidate "$ORACLE" \
  > "$ROOT/logs/fixed-logits-candidate.log"
candidate_status=$?
if [ "$candidate_status" -eq 3 ]; then
  "$VENV/bin/python" "$CONFIG/cuda28_dft_loss_pair.py" candidate "$ORACLE" \
    >> "$ROOT/logs/fixed-logits-candidate.log"
else
  test "$candidate_status" -eq 0
fi
set -e
touch "$ROOT/logs/candidate-loss-jit-ready"

export DFT_MODEL="$MODEL" DFT_DATASET="$DATASET" DFT_OUTPUT_DIR="$OUTPUT"
export CUDA28_DFT_PHASE=public-sft
bash "$CONFIG/dft.sh" 2>&1 | tee "$ROOT/logs/public-dft-sft.log"

env -u JITTOR_TORCH_SHIM -u JITTOR_COMPAT_SOURCE \
  PYTHONPATH="$ROOT/native-torch:$SHARED_SITE_FORMAL:$SITE:$SHARED_SITE_BASE" \
  "$VENV/bin/python" -S - "$ROOT" "$MODEL" "$OUTPUT" "$TRACE" "$ORACLE" <<'PY'
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
from safetensors import safe_open

root, model, output, trace, oracle = map(Path, sys.argv[1:])
states = list(output.rglob('trainer_state.json'))
if not states:
    raise SystemExit('public Swift SFT did not leave TrainerState.json')
state = max((json.loads(p.read_text()) for p in states), key=lambda x: int(x.get('global_step', 0)))
args_files = list(output.rglob('args.json'))
if not args_files:
    raise SystemExit('public Swift SFT did not save CLI args')
args = json.loads(max(args_files, key=lambda p: p.stat().st_mtime_ns).read_text())
if int(state.get('global_step', 0)) != 4:
    raise SystemExit(f"expected four public SFT steps, got {state.get('global_step')}")
losses = [x['loss'] for x in state.get('log_history', []) if 'loss' in x]
if not losses or any(not math.isfinite(float(v)) for v in losses):
    raise SystemExit(f'public SFT loss history missing or non-finite: {losses}')
if args.get('tuner_type') != 'full' or args.get('enable_dft_loss') is not True:
    raise SystemExit(f"expected full tuning with DFT enabled, got {args.get('tuner_type')!r}, {args.get('enable_dft_loss')!r}")

events = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()]
public_events = [e for e in events if e.get('phase') == 'public-sft']
swift_trainers = root / 'venv/lib/python3.11/site-packages/swift/trainers'
trainer_source = (swift_trainers / 'seq2seq_trainer.py').read_text()
loss_source = (swift_trainers / 'utils.py').read_text()
dispatch = 'per_token_loss_func(outputs, labels, enable_dft_loss=self.args.enable_dft_loss)'
if dispatch not in trainer_source or 'self.args.enable_dft_loss or loss_scale is not None' not in trainer_source:
    raise SystemExit('installed public Swift trainer source does not dispatch DFT from saved arguments')
if 'if enable_dft_loss:' not in loss_source or 'loss *= target_probs' not in loss_source:
    raise SystemExit('installed public Swift loss helper is missing the pinned DFT equation')
if any(e.get('enable_dft_loss') is not True or e.get('dft_branch_entered') is not True for e in public_events):
    raise SystemExit('a captured public DFT trace event had the flag disabled')

checkpoints = sorted(output.rglob('model.safetensors'), key=lambda p: p.stat().st_mtime_ns)
checkpoint = next((p for p in reversed(checkpoints) if 'checkpoint-4' in str(p)), None)
if checkpoint is None:
    raise SystemExit('missing final full-parameter checkpoint-4')
base_weights = model / 'model.safetensors'
key = 'model.layers.0.self_attn.q_proj.weight'
if torch.__version__ != '2.11.0+cpu':
    raise SystemExit(f'expected native CPU Torch to inspect bfloat16 weights, got {torch.__version__}')
with safe_open(str(base_weights), framework='pt') as base, safe_open(str(checkpoint), framework='pt') as tuned:
    if key not in base.keys() or key not in tuned.keys():
        raise SystemExit(f'expected full model parameter missing: {key}')
    before, after = base.get_tensor(key), tuned.get_tensor(key)
changed = int(torch.count_nonzero(before != after).item())
if changed == 0:
    raise SystemExit('selected full-model parameter did not change after optimizer steps')
max_delta = float((before.float() - after.float()).abs().max().item())

result = {
    'task': 'CUDA-28',
    'entry': 'official public swift sft CLI adapted from examples/train/full/dft.sh',
    'global_step': int(state['global_step']),
    'finite_training_losses': [float(v) for v in losses],
    'dft_runtime_trace_events': len(public_events),
    'dft_dispatch_evidence': 'saved full/DFT CLI args plus installed pinned Swift trainer dispatch and helper equation',
    'trainer_source_sha256': hashlib.sha256((swift_trainers / 'seq2seq_trainer.py').read_bytes()).hexdigest(),
    'loss_source_sha256': hashlib.sha256((swift_trainers / 'utils.py').read_bytes()).hexdigest(),
    'fixed_logits_oracle': json.loads(oracle.with_suffix('.candidate.json').read_text()),
    'updated_parameter': key,
    'changed_elements': changed,
    'max_abs_parameter_delta': max_delta,
    'checkpoint': str(checkpoint),
    'base_weights_sha256': hashlib.sha256(base_weights.read_bytes()).hexdigest(),
    'checkpoint_weights_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
}
(root / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
PY
echo CUDA28_DFT_PASSED
