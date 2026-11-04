#!/usr/bin/env bash
#SBATCH --job-name=msw-c14-pairs
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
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
export CUDA14_JOB_SCRATCH="$scratch"
export CUDA14_RUNS_ROOT="$scratch/runs"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
printf 'CUDA14_PAIR_START job=%s node=%s scratch=%s free_bytes=%s\n' "$SLURM_JOB_ID" "$SLURMD_NODENAME" "$scratch" "$free_bytes"

# Native references for the two remaining seeds. Seed 42's complete native
# trace is already retained at task/runs/torch-seed42-job152248.
for seed in 43 44; do
  bash "$source/run_one.sh" torch "$seed"
done

# First candidate process owns the cold CUDA JIT; release the external JIT
# lease after its first actual step, then continue this same bounded job.
comparison_failed=0
for seed in 42 43 44; do
  bash "$source/run_one.sh" jittor "$seed"
done

for seed in 42 43 44; do
  if [[ "$seed" == 42 ]]; then
    oracle="$task/runs/torch-seed42-job152248"
  else
    oracle="$CUDA14_RUNS_ROOT/torch-seed${seed}-job${SLURM_JOB_ID}"
  fi
  candidate="$CUDA14_RUNS_ROOT/jittor-seed${seed}-job${SLURM_JOB_ID}"
  set +e
  "$state/envs/oracle/bin/python" "$source/compare_public_sft.py" \
    --oracle "$oracle" --candidate "$candidate" \
    --output "$task/comparisons/$SLURM_JOB_ID/seed-${seed}.json"
  compare_rc=$?
  set -e
  if (( compare_rc != 0 )); then comparison_failed=1; fi
  cp "$oracle/run.json" "$task/manifests/$SLURM_JOB_ID/torch-seed${seed}.json"
  cp "$candidate/run.json" "$task/manifests/$SLURM_JOB_ID/jittor-seed${seed}.json"
done
if (( comparison_failed != 0 )); then
  printf 'CUDA14_PAIR_BATCH_NUMERIC_FAILURE job=%s comparisons=%s\n' \
    "$SLURM_JOB_ID" "$task/comparisons/$SLURM_JOB_ID"
  exit 1
fi
printf 'CUDA14_PAIR_BATCH_PASS job=%s comparisons=%s\n' "$SLURM_JOB_ID" "$task/comparisons/$SLURM_JOB_ID"
