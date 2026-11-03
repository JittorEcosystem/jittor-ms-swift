#!/usr/bin/env bash
#SBATCH --job-name=msw-c15-dora-candidate
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-15/logs/candidate-%j.log
set -euo pipefail
state=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
task="$state/tasks/CUDA-15"
source_root="$state/source-audit/CUDA-15"
fixture="$task/inputs/locked-dora-fixture-9230f301/9230f3017c58f8cb5190bb18d4cbd49f5cc0fd94d206163561bfaa94442cbcca"
mkdir -p "$task/tmp/$SLURM_JOB_ID" "$task/runs/dora-cuda-audit" "$task/logs"
cd "$task/tmp/$SLURM_JOB_ID"
hostname
date -Is
nvidia-smi
export JT_BUILD_CUDA_ARCHS=89 JT_USE_PARALLEL_OP_COMPILER=0
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export CUDA15_ROOT="${CUDA15_ROOT:-$task/runs/dora-cuda-audit}"
export CUDA15_INPUT="$fixture"
export CUDA15_INITIAL_STATE="$task/inputs/locked-dora-fixture-9230f301/provenance/r5/initial-step0.npz"
export CUDA15_CANDIDATE_PYTHON="$state/envs/formal-candidate/bin/python"
export CUDA15_CANDIDATE_PYTHONPATH="$source_root/downstream:$source_root/downstream/python"
"$source_root/run_cuda_audit.sh" candidate
