#!/usr/bin/env bash
#SBATCH --job-name=msw-c26-padfree
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-26/logs/padding-free-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-26/logs/padding-free-%j.err
set -euo pipefail

STATE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
TASK="$STATE/tasks/CUDA-26"
SRC="$TASK/source/padding-free"
BASE="$STATE/envs/formal-candidate"
CORE_SITE="$STATE/tasks/CUDA-31/prefix-verified/lib/python3.11/site-packages"
SHIM_SITE="$TASK/envs/flash-attn-shim-507/lib/python3.11/site-packages"
SWIFT="$STATE/sources/swift-git-ff512877"
MODEL=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
DATA=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261007-qwen2-public-causal-fullparam-fp32/train.jsonl
CHECKPOINT=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/optim-20261020/output/sft-packing-bf16/checkpoint-2
RUN="$TASK/runs/padding-free-$SLURM_JOB_ID"
CACHE="$TASK/cache/cuda26-padding-free-core507-cp311-cu122-sm89"
mkdir -p "$RUN" "$TASK/tmp/$SLURM_JOB_ID"
"$BASE/bin/python" "$CORE_SITE/jittor/compat/shim/deploy.py" --target "$SHIM_SITE"
cmp "$CORE_SITE/jittor/compat/shim/resources/stubs/flash_attn/__init__.py" "$SHIM_SITE/flash_attn/__init__.py"
PYTHONPATH="$CORE_SITE:$SHIM_SITE" "$BASE/bin/python" -c 'import importlib.metadata as m, importlib.util; s=importlib.util.find_spec("flash_attn"); assert s and "/flash_attn/__init__.py" in s.origin, s; assert m.version("flash-attn")=="2.7.4.post1"'
export HOME="$TASK/home" TMPDIR="$TASK/tmp/$SLURM_JOB_ID"
export PATH="$BASE/bin:$PATH"
export PYTHONPATH="$CORE_SITE:$SHIM_SITE:$SWIFT:$SRC/tools/training:$SRC/tools:$SRC/upstream/snapshot${PYTHONPATH:+:$PYTHONPATH}"
export JITTOR_ECOSYSTEM_PACKAGE_SITE="$CORE_SITE"
export JITTOR_HOME="$CACHE/jittor" XDG_CACHE_HOME="$CACHE/xdg"
export JITTOR_TORCH_CACHE_ROOT="$CACHE/shim" JITTOR_TORCH_RUNTIME_ROOT="$CACHE/runtime"
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89
export JT_BUILD_CACHE_NAME=cuda26-padding-free-core507-qwen2
export JITTOR_ECOSYSTEM_TF32=0 JITTOR_TORCH_SHIM=1 JITTOR_TORCH_SKIP_EXT_BUILD=1
export FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_DEACTIVATE_ASYNC_LOAD=1 WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export CUDA26_REPO_ROOT="$SRC" CUDA26_MODEL_DIR="$MODEL" CUDA26_DATASET="$DATA"
export CUDA26_CHECKPOINT="$CHECKPOINT" CUDA26_SWIFT_SOURCE="$SWIFT"
export CUDA26_FLASH_ATTN_OVERLAY="$SHIM_SITE"
export CUDA26_RECEIPT="$RUN/acceptance.json"
export CUDA26_EXPECTED_REPO_COMMIT="$(cat "$TASK/source/padding-free.commit")"

test -f "$MODEL/model.safetensors" && test -f "$DATA" && test -f "$CHECKPOINT/adapter_model.safetensors"
test -x "$nvcc_path"
test "$(git -C "$SRC" rev-parse HEAD)" = "$CUDA26_EXPECTED_REPO_COMMIT"
test "$(git -C "$SWIFT" rev-parse HEAD)" = ff5128777dd3dc5538f1a95fbcc29442c327d7d2
cd "$SRC"
"$BASE/bin/python" -u -m pytest -q -s --confcutdir="$SRC/tests/integration" \
  -p no:cacheprovider tests/integration/test_cuda_padding_free_acceptance.py \
  2>&1 | tee "$RUN/pytest.log"
