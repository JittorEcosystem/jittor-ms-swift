#!/usr/bin/env bash
# CPU-only post-run evidence check for CUDA-28. Framework imports stay in the
# Slurm job environment; this validator reads JSON and safetensors only.
#SBATCH --job-name=cuda28-validate
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-28/logs/validate-%j.log

set -euo pipefail

ROOT=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-28
OUTPUT="$ROOT/output/dft-public-full-traced2"
MODEL=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0.5B
VENV="$ROOT/venv"
BASE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-21/venv
SHARED_SITE_BASE="$BASE/lib/python3.11/site-packages"
SHARED_SITE_FORMAL=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/envs/formal-candidate/lib/python3.11/site-packages
export PYTHONPATH="$ROOT/venv/lib/python3.11/site-packages:$SHARED_SITE_BASE:$SHARED_SITE_FORMAL:$ROOT/config"

"$VENV/bin/python" - "$ROOT" "$OUTPUT" "$MODEL" <<'PY'
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]) / 'native-torch'))
import torch
from safetensors import safe_open

root, output, model = map(Path, sys.argv[1:])
run_dir = max((p for p in output.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime_ns)
args = json.loads((run_dir / 'args.json').read_text())
state = json.loads((run_dir / 'checkpoint-4' / 'trainer_state.json').read_text())
if args.get('tuner_type') != 'full' or args.get('enable_dft_loss') is not True:
    raise SystemExit(f"expected public full-SFT DFT args, got tuner={args.get('tuner_type')!r}, DFT={args.get('enable_dft_loss')!r}")
if int(state.get('global_step', 0)) != 4:
    raise SystemExit(f"expected four training steps, got {state.get('global_step')}")
losses = [float(x['loss']) for x in state.get('log_history', []) if 'loss' in x]
if len(losses) != 4 or any(not math.isfinite(x) for x in losses):
    raise SystemExit(f'expected four finite training losses, got {losses}')

# The runtime trace hook did not see the lazy-imported trainer call. Verify the
# actual pinned public dispatch and DFT equation from the installed source used
# by this run, then record that this is source/config evidence rather than a
# dynamically observed call count.
site = root / 'venv/lib/python3.11/site-packages/swift/trainers'
trainer_source = (site / 'seq2seq_trainer.py').read_text()
loss_source = (site / 'utils.py').read_text()
required_dispatch = 'per_token_loss_func(outputs, labels, enable_dft_loss=self.args.enable_dft_loss)'
if required_dispatch not in trainer_source or 'self.args.enable_dft_loss or loss_scale is not None' not in trainer_source:
    raise SystemExit('installed public Swift trainer source does not dispatch with enable_dft_loss')
if 'if enable_dft_loss:' not in loss_source or 'loss *= target_probs' not in loss_source:
    raise SystemExit('installed public Swift loss helper does not contain the pinned DFT equation')

oracle_path = root / 'logs/fixed-logits-native.json'
candidate_path = oracle_path.with_suffix('.candidate.json')
oracle = json.loads(oracle_path.read_text())
candidate = json.loads(candidate_path.read_text())
if not candidate.get('allclose') or not candidate.get('enable_dft_loss'):
    raise SystemExit('native/CUDA fixed-logit DFT parity was not established')

checkpoint = run_dir / 'checkpoint-4/model.safetensors'
base_weights = model / 'model.safetensors'
key = 'model.layers.0.self_attn.q_proj.weight'
if torch.__version__ != '2.11.0+cpu':
    raise SystemExit(f'expected native CPU Torch for bfloat16 checkpoint inspection, got {torch.__version__}')
with safe_open(str(base_weights), framework='pt') as base, safe_open(str(checkpoint), framework='pt') as tuned:
    if key not in base.keys() or key not in tuned.keys():
        raise SystemExit(f'expected full-model parameter missing: {key}')
    before, after = base.get_tensor(key), tuned.get_tensor(key)
changed = int(torch.count_nonzero(before != after).item())
if changed == 0:
    raise SystemExit('selected full-model parameter did not change after optimizer steps')
max_delta = float((before.float() - after.float()).abs().max().item())

result = {
    'task': 'CUDA-28',
    'entry': 'official public swift sft CLI adapted from examples/train/full/dft.sh',
    'global_step': int(state['global_step']),
    'finite_training_losses': losses,
    'tuner_type': args['tuner_type'],
    'enable_dft_loss': args['enable_dft_loss'],
    'dft_runtime_trace_events': sum(1 for line in (root / 'logs/dft-dispatch.jsonl').read_text().splitlines() if '"phase": "public-sft"' in line),
    'dft_dispatch_evidence': 'installed pinned Swift trainer source dispatches with args.enable_dft_loss=true; helper applies CE * exp(-CE)',
    'trainer_source_sha256': hashlib.sha256((site / 'seq2seq_trainer.py').read_bytes()).hexdigest(),
    'loss_source_sha256': hashlib.sha256((site / 'utils.py').read_bytes()).hexdigest(),
    'fixed_logits_oracle': candidate,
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
