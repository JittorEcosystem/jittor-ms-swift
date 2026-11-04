#!/usr/bin/env bash
#SBATCH --job-name=msw-c14-seed42
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-14/logs/slurm-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-14/logs/slurm-%j.err

set -euo pipefail
state=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
task="$state/tasks/CUDA-14"
source="$state/source-audit/CUDA-14/downstream/tools/task_lisa"
scratch="${SLURM_TMPDIR:-/tmp/$USER/cuda14-$SLURM_JOB_ID}"
mkdir -p "$scratch/runs" "$scratch/tmp" "$task/comparisons/$SLURM_JOB_ID" "$task/manifests/$SLURM_JOB_ID"
free_bytes=$(df -PB1 "$scratch" | awk 'NR==2 {print $4}')
if (( free_bytes < 60 * 1024 * 1024 * 1024 )); then
  echo "Insufficient node-local scratch: ${free_bytes} bytes available; need at least 60 GiB" >&2
  exit 73
fi
native="$task/runs/torch-seed42-job152248"
if [[ ! -s "$native/step-1.npz" || ! -s "$native/step-2.npz" || ! -s "$native/step-3.npz" ]]; then
  echo "Required retained native seed42 traces are missing" >&2
  exit 74
fi
export CUDA14_JOB_SCRATCH="$scratch"
export CUDA14_RUNS_ROOT="$scratch/runs"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
printf 'CUDA14_SEED42_START job=%s node=%s scratch=%s free_bytes=%s native=%s\n' "$SLURM_JOB_ID" "$SLURMD_NODENAME" "$scratch" "$free_bytes" "$native"

bash "$source/run_one.sh" jittor 42
candidate="$CUDA14_RUNS_ROOT/jittor-seed42-job$SLURM_JOB_ID"
set +e
"$state/envs/oracle/bin/python" "$source/compare_public_sft.py" \
  --oracle "$native" --candidate "$candidate" \
  --output "$task/comparisons/$SLURM_JOB_ID/seed-42.json"
compare_rc=$?
set -e
cp "$native/run.json" "$task/manifests/$SLURM_JOB_ID/torch-seed42.json"
cp "$candidate/run.json" "$task/manifests/$SLURM_JOB_ID/jittor-seed42.json"
cp "$task/comparisons/$SLURM_JOB_ID/seed-42.json" "$scratch/seed-42.json"
sha256sum "$task/manifests/$SLURM_JOB_ID/torch-seed42.json" "$task/manifests/$SLURM_JOB_ID/jittor-seed42.json" "$task/comparisons/$SLURM_JOB_ID/seed-42.json"
if (( compare_rc != 0 )); then
  printf 'CUDA14_SEED42_NUMERIC_FAILURE job=%s comparison=%s\n' "$SLURM_JOB_ID" "$task/comparisons/$SLURM_JOB_ID/seed-42.json"
  exit "$compare_rc"
fi
printf 'CUDA14_SEED42_PASS job=%s comparison=%s\n' "$SLURM_JOB_ID" "$task/comparisons/$SLURM_JOB_ID/seed-42.json"
