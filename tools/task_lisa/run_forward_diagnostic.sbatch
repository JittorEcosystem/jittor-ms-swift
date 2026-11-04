#!/usr/bin/env bash
#SBATCH --job-name=msw-c14-forward-diag
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-14/logs/slurm-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-14/logs/slurm-%j.err

set -euo pipefail
state=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
task="$state/tasks/CUDA-14"
source="$state/source-audit/CUDA-14/downstream/tools/task_lisa"
scratch="${SLURM_TMPDIR:-/tmp/$USER/cuda14-$SLURM_JOB_ID}"
mkdir -p "$scratch/runs" "$scratch/tmp" "$task/diagnostics/$SLURM_JOB_ID"
free_bytes=$(df -PB1 "$scratch" | awk 'NR==2 {print $4}')
if (( free_bytes < 40 * 1024 * 1024 * 1024 )); then
  echo "Insufficient node-local scratch: ${free_bytes} bytes available; need at least 40 GiB" >&2
  exit 73
fi
export CUDA14_JOB_SCRATCH="$scratch"
export CUDA14_RUNS_ROOT="$scratch/runs"
export CUDA14_PROBE_STEPS=1 CUDA14_CAPTURE_LAYER_OUTPUTS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
printf 'CUDA14_FORWARD_DIAG_START job=%s node=%s scratch=%s free_bytes=%s\n' "$SLURM_JOB_ID" "$SLURMD_NODENAME" "$scratch" "$free_bytes"

bash "$source/run_one.sh" torch 42
bash "$source/run_one.sh" jittor 42
oracle="$scratch/runs/torch-seed42-job$SLURM_JOB_ID"
candidate="$scratch/runs/jittor-seed42-job$SLURM_JOB_ID"
diagnostic="$task/diagnostics/$SLURM_JOB_ID"
"$state/envs/oracle/bin/python" "$source/compare_layer_activations.py" \
  --oracle "$oracle" --candidate "$candidate" --output "$diagnostic/layer-activations.json"
for runtime in torch jittor; do
  cp "$scratch/runs/$runtime-seed42-job$SLURM_JOB_ID/run.json" "$diagnostic/$runtime-run.json"
  cp "$scratch/runs/$runtime-seed42-job$SLURM_JOB_ID/step-1.npz" "$diagnostic/$runtime-step-1.npz"
  cp "$scratch/runs/$runtime-seed42-job$SLURM_JOB_ID/activations-step-1.npz" "$diagnostic/$runtime-activations-step-1.npz"
done
sha256sum "$diagnostic"/*
printf 'CUDA14_FORWARD_DIAG_COMPLETE job=%s output=%s\n' "$SLURM_JOB_ID" "$diagnostic"
