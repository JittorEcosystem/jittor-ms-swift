#!/usr/bin/env bash
#SBATCH --job-name=msw-c14-native
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-14/logs/slurm-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-14/logs/slurm-%j.err

set -euo pipefail
script=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/source-audit/CUDA-14/downstream/tools/task_lisa/run_one.sh
for seed in 42 43 44; do
  bash "$script" torch "$seed"
done
