#!/usr/bin/env bash
#SBATCH --job-name=msw-c15-dora-pytest
#SBATCH --partition=s1
#SBATCH --nodelist=cscg-qh17
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-15/test-acceptance-20261104/model-level/logs/dora-pytest-%j.log
set -euo pipefail
state=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
task="$state/tasks/CUDA-15"
repo="$task/test-acceptance-20261104/repo"
overlay="$task/test-acceptance-20261104/candidate-overlay"
fixture="$task/inputs/locked-dora-fixture-9230f301/9230f3017c58f8cb5190bb18d4cbd49f5cc0fd94d206163561bfaa94442cbcca"
checkpoint="$task/runs/dora-cuda-nodropout-eight-v1/candidate/output/checkpoint-8"
out="$task/test-acceptance-20261104/model-level/pytest-$SLURM_JOB_ID"
mkdir -p "$out/home"
cd "$repo"
echo "repository_commit=a6599d0775018d77da2f9f26eea99fd0fd6f58fa"
echo "framework_commit=0a23c2410cf3571e15200466b4caf4019f90d8cf"
echo "swift_commit=ff5128777dd3dc5538f1a95fbcc29442c327d7d2"
echo "source_training_job=151460 checkpoint_global_step=8"
echo "previous_save_job=155453 previous_reload_job=155596"
echo "pytest_node=tests/test_dora_cuda_checkpoint_reload.py::test_dora_cuda_checkpoint_reload"
sha256sum tests/test_dora_cuda_checkpoint_reload.py examples/train/tuners/dora/test_dora_cuda_checkpoint_reload.py upstream/snapshot/tests/tuners/test_swift_base.py "$fixture/base/model.safetensors" "$checkpoint/adapter_model.safetensors" "$checkpoint/adapter_config.json" "$checkpoint/trainer_state.json"
python3 -c 'import json,sys; x=json.load(open(sys.argv[1])); assert x["global_step"]==8; print("checkpoint_global_step=",x["global_step"])' "$checkpoint/trainer_state.json"
hostname
date -Is
nvidia-smi
export HOME="$out/home" CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MODELSCOPE_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPATH="$overlay:$repo:$repo/python"
export JITTOR_TORCH_SHIM=1 backend_fallback=error use_cuda=1 use_parallel_op_compiler=0 DISABLE_MULTIPROCESSING=1
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export JITTOR_HOME="$task/runs/dora-cuda-audit/candidate/jittor-home"
export CCACHE_DIR="$task/runs/dora-cuda-audit/candidate/ccache" CCACHE_NOHASHDIR=1
export MS_SWIFT_DELIVERY_RUNTIME=jittor
export CUDA15_DORA_BASE="$fixture/base"
export CUDA15_DORA_CHECKPOINT="$checkpoint"
export CUDA15_DORA_OUTPUT="$out/roundtrip"
py="$state/envs/formal-candidate/bin/python"
echo "exact_command=$py -m pytest -q -s tests/test_dora_cuda_checkpoint_reload.py::test_dora_cuda_checkpoint_reload"
"$py" -m pytest -q -s --junitxml="$out/junit.xml" tests/test_dora_cuda_checkpoint_reload.py::test_dora_cuda_checkpoint_reload
sha256sum "$out/pytest-save.json" "$out/pytest-reload.json" "$out/roundtrip/adapter_model.safetensors" "$out/roundtrip/cuda-probe.pt"
