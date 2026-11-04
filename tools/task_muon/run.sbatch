#!/usr/bin/env bash
#SBATCH --job-name=msw-c30-muon
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/tasks/CUDA-30/logs/slurm-%j.out
#SBATCH --error=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/tasks/CUDA-30/logs/slurm-%j.err
set -euo pipefail

export CUDA30_TASK_ROOT=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/tasks/CUDA-30
export CUDA30_REPO=/home/xinshen/projects/ms-swift-cuda/jittor-lab/worktrees/cuda30-ms-swift
export CUDA30_PYTHON=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/envs/formal-candidate/bin/python
export CUDA30_NATIVE_PYTHON=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261003-python311/venv/bin/python
export CUDA30_SWIFT_SOURCE="$CUDA30_REPO/upstream/snapshot/source"
export CUDA30_NVCC=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export CUDA30_SITE="$CUDA30_TASK_ROOT/overlay/site"
export CUDA30_MODEL=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
export CUDA30_DATA=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261004-qwen2-sft-v5/train.jsonl
export CUDA30_OPT=${CUDA30_OPT:-muon}
mkdir -p "$CUDA30_TASK_ROOT/logs"
"$CUDA30_REPO/tools/task_muon/run_optimizer.sh"
