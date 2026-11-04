#!/usr/bin/env bash
#SBATCH --job-name=msw-c14-lisa
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-14/logs/slurm-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-14/logs/slurm-%j.err

set -euo pipefail
runtime=${RUNTIME:?submit with --export=ALL,RUNTIME=torch|jittor}
seed=${SEED:?submit with --export=ALL,SEED=42|43|44}
source /home/xinshen/_state/jittor-ms-swift-cuda-20261102/source-audit/CUDA-14/downstream/tools/task_lisa/run_one.sh "$runtime" "$seed"
