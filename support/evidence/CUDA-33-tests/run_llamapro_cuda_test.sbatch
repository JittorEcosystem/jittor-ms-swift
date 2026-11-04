#!/usr/bin/env bash
#SBATCH --job-name=msw-c33-pytest
#SBATCH --partition=s1
#SBATCH --nodelist=cscg-qh04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-33/logs/test-%j.log
set -uo pipefail

base=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
state="$base/tasks/CUDA-33"
source="$base/source-audit/CUDA-33/downstream"
python="$base/envs/formal-candidate/bin/python"
model=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
dataset=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261004-qwen2-sft-v5/train.jsonl
run="$state/output/test-$SLURM_JOB_ID"

unset JITTOR_COMPAT_SOURCE JITTOR_TORCH_INDEPENDENT
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_DEACTIVATE_ASYNC_LOAD=1 JITTOR_ECOSYSTEM_TF32=0 JITTOR_TORCH_SHIM=1
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export JITTOR_HOME="$state/cache/fa124-f829-cp311-cuda12.2-sm89"
export JITTOR_TORCH_CACHE_ROOT="$state/cache/torch-shim"
export XDG_CACHE_HOME="$state/cache/xdg" HF_HOME="$state/cache/hf"
export TMPDIR="$state/tmp/test-$SLURM_JOB_ID"
export JT_BUILD_CACHE_NAME=cuda-33-llamapro
export PYTHONPATH="$state/envs/cuda33-site"
export MODEL="$model" DATASET="$dataset" SWIFT_CLI="$base/envs/formal-candidate/bin/swift"
export CUDA33_TEST_RUN_DIR="$run"
: "${CUDA33_REPO_COMMIT:?set from the exact deployed downstream archive commit}"
export CUDA33_CORE_COMMIT=fa124604ffbca11ec2236b647d0725621d5b1298
export CUDA33_COMPAT_COMMIT=f82913e38fbf0487e64a898449a75e1021e520c4
export CUDA33_SWIFT_COMMIT=ff5128777dd3dc5538f1a95fbcc29442c327d7d2
mkdir -p "$run" "$TMPDIR"
cd "$source"

{
  nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
  sha256sum "$model/config.json" "$model/model.safetensors" "$model/tokenizer.json" "$dataset"
  "$python" - <<'PY'
import importlib.metadata as md
for name in ("jittor-ms-swift", "jittor", "jittor-compat", "ms-swift", "transformers", "trl", "pytest"):
    print("PACKAGE", name, md.version(name))
PY
} > "$run/environment.log" 2>&1

command=("$python" -m pytest -q -ra tests/test_llamapro_cuda.py::test_qwen2_llamapro_two_block_sft_and_reload)
printf '%q ' "${command[@]}" > "$run/command.txt"
printf '\n' >> "$run/command.txt"
"${command[@]}" > "$run/pytest.log" 2>&1
test_exit=$?
python3 - "$run/test-run.json" "$SLURM_JOB_ID" "$SLURMD_NODENAME" "$test_exit" <<'PY'
import json,sys
json.dump({"job_id":sys.argv[2],"node":sys.argv[3],"device":"cuda","test_exit":int(sys.argv[4]),"nodeid":"tests/test_llamapro_cuda.py::test_qwen2_llamapro_two_block_sft_and_reload"},open(sys.argv[1],"w"),indent=2)
PY
exit "$test_exit"
