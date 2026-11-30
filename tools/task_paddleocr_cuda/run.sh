#!/usr/bin/env bash
set -euo pipefail

mode=${1:?Use run.sh native or jittor}
case "$mode" in native|jittor) ;; *) exit 2 ;; esac
tool=$(cd "$(dirname "$0")" && pwd -P)
project=$(cd "$tool/../.." && pwd -P)
: "${SWIFT_SOURCE:?Set the pinned MS-Swift source checkout}"
: "${PADDLE_MODEL_DIR:?Set the verified PaddleOCR-VL-1.6 snapshot}"
: "${PADDLE_PYTHON:?Set the Python of the selected runtime}"
: "${PADDLE_OUTPUT:?Set a new absolute result directory outside the checkout}"
: "${CUDA_VISIBLE_DEVICES:?Select one allocated RTX 4090}"
for path in "$SWIFT_SOURCE" "$PADDLE_MODEL_DIR" "$PADDLE_PYTHON" "$PADDLE_OUTPUT"; do
    [[ $path = /* ]] || { echo "Expected an absolute path: $path" >&2; exit 2; }
done
[[ $CUDA_VISIBLE_DEVICES != *,* ]]
out_parent=$(cd "$(dirname "$PADDLE_OUTPUT")" && pwd -P)
case "$out_parent/" in "$project/"*) echo "Keep results outside the checkout." >&2; exit 2 ;; esac

pin=ff5128777dd3dc5538f1a95fbcc29442c327d7d2
relative=examples/models/paddle_ocr/train.sh
test "$(git -C "$SWIFT_SOURCE" rev-parse HEAD)" = "$pin"
git -C "$SWIFT_SOURCE" diff --quiet HEAD --
test -s "$PADDLE_MODEL_DIR/model.safetensors"
mkdir "$PADDLE_OUTPUT"

export PADDLE_ALLOCATED_GPU="$CUDA_VISIBLE_DEVICES"
export PADDLE_PYTHON PADDLE_MODEL_DIR PADDLE_OUTPUT
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$SWIFT_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$tool/bin:$(dirname "$PADDLE_PYTHON"):$PATH"
if [[ $mode == jittor ]]; then
    : "${JITTOR_FLASH_ATTN_JITTOR_SRC:?Set the official FlashAttention checkout}"
    : "${CUDA_HOME:?Set the CUDA 13 toolkit directory}"
    : "${PADDLE_CUDA_RUNTIME_LIB:?Set the CUDA runtime library directory}"
    [[ $JITTOR_FLASH_ATTN_JITTOR_SRC = /* && $CUDA_HOME = /* && $PADDLE_CUDA_RUNTIME_LIB = /* ]]
    [[ $(git -C "$JITTOR_FLASH_ATTN_JITTOR_SRC" rev-parse HEAD) == 060c9188beec3a8b62b33a3bfa6d5d2d44975fab ]]
    git -C "$JITTOR_FLASH_ATTN_JITTOR_SRC" diff --quiet HEAD --
    [[ $(git -C "$JITTOR_FLASH_ATTN_JITTOR_SRC/csrc/cutlass" rev-parse HEAD) == dc4817921edda44a549197ff3a9dcf5df0636e7b ]]
    test -x "$CUDA_HOME/bin/nvcc"
    test -d "$PADDLE_CUDA_RUNTIME_LIB"
    scratch=$(mktemp -d "${TMPDIR:-/tmp}/paddleocr-cuda.XXXXXX")
    base="$project/tools/task_qwen3_vl_cuda"
    core="$scratch/core"
    shim="$scratch/flash-shim"
    mkdir "$core" "$shim"
    env -u JITTOR_TORCH_SHIM "$PADDLE_PYTHON" "$base/stage_runtime.py" "$core"
    (
        cd "$core"
        if git apply --check "$base/compat-bootstrap.patch" 2>/dev/null; then
            git apply "$base/compat-bootstrap.patch"
        else
            git apply --reverse --check "$base/compat-bootstrap.patch"
        fi
        git apply "$base/mixed/runtime.patch"
        git apply "$tool/runtime.patch"
    )
    cp -R "$base/flash_attn-2.7.4.post1.dist-info" "$shim/"
    ln -s "$core/jittor/compat/shim/resources/stubs/flash_attn" "$shim/"
    export PYTHONPATH="$core:$shim:$PYTHONPATH"
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib:$PADDLE_CUDA_RUNTIME_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export LIBRARY_PATH="$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export JITTOR_HOME="$scratch/jittor-cache" XDG_CACHE_HOME="$scratch/cache"
    export JITTOR_TORCH_SHIM=1 JITTOR_TORCH_KEEP_HOME=1 JITTOR_TORCH_SKIP_EXT_BUILD=1 JITTOR_CUDA_WHEEL_DISABLE=1
    export JT_BACKEND=cuda JT_USE_CUDA=1 JT_BUILD_USE_MPI=0 JT_BUILD_USE_MKL=0 JT_BUILD_USE_NCCL=0
    export JT_ASYNC_EXECUTION=0 JT_BUILD_CUDA_ARCHS=89 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=8
    export JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc" backend_fallback=error
    export JITTOR_FLASH_ATTN_JITTOR_SRC JITTOR_FLASH_ATTN_JITTOR_REQUIRED=1
    export JITTOR_FLASH_ATTN_HEAD_DIMS=96,128 JITTOR_FLASH_ATTN_DTYPES=bf16
    export PADDLE_EXTERNAL_PLUGIN="$tool/acceptance.py"
    export PADDLE_RUNTIME_RECEIPT="$PADDLE_OUTPUT/training-runtime.json"
else
    unset JITTOR_TORCH_SHIM JT_USE_CUDA
fi
"$PADDLE_PYTHON" - "$mode" > "$PADDLE_OUTPUT/preflight.log" <<'PY'
import sys
import torch
import transformers
import peft
import flash_attn

assert transformers.__version__ == "5.2.0"
assert peft.__version__ == "0.18.1"
assert torch.cuda.device_count() == 1
device = torch.cuda.get_device_name(0)
assert device.endswith("RTX 4090"), device
if sys.argv[1] == "jittor":
    import jittor
    assert isinstance(torch.empty(1, device="cuda"), jittor.Var)
else:
    assert "+jittor" not in torch.__version__
print(torch.__version__, transformers.__version__, peft.__version__, flash_attn.__version__, device)
PY
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv -l 1 > "$PADDLE_OUTPUT/gpu.csv" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
cd "$PADDLE_OUTPUT"
bash "$SWIFT_SOURCE/$relative" > "$PADDLE_OUTPUT/train.log" 2>&1
