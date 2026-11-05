#!/usr/bin/env bash
#SBATCH --job-name=msw-c05-testaccept
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-05/test-acceptance/slurm-%j.log
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-05/test-acceptance/slurm-%j.log

set -euo pipefail
TASK=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-05
REPO=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/source-audit/CUDA-05/source
FIXED_TEST="$REPO/upstream/snapshot/tests/train/test_resume_from_checkpoint.py"
RUNNER=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-05/test-acceptance/pytest_adapted_resume.py
EVIDENCE="$TASK/test-acceptance/test-acceptance-audit.json"
mkdir -p "$TASK/test-acceptance"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
# Reuse the exact completed CUDA-05 Jittor build from job 150500.
export JITTOR_HOME="$TASK/cache/jittor-c05-150500"
export JT_BUILD_CACHE_NAME=cuda05-150500
export JT_BUILD_CUDA_ARCHS=89
export JT_CUDA_KERNEL_MATH=strict
export JT_USE_PARALLEL_OP_COMPILER=0
export use_cutt=0 use_nccl=0
export PYTHONPATH="$REPO/tools:$REPO/upstream/snapshot/tests${PYTHONPATH:+:$PYTHONPATH}"
export C05_UPSTREAM_TEST="$FIXED_TEST"
export C05_MODEL_PATH="$TASK/output-final/model"
export C05_DATA_PATH="$TASK/output-final/train.jsonl"
export C05_EVIDENCE_PATH="$EVIDENCE"
cd "$TASK"
"$TASK/env/bin/python" -u -m pytest -q -s --confcutdir="$TASK/test-acceptance" -p no:cacheprovider "$RUNNER"
