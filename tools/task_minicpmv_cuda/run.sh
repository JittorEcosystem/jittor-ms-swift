#!/usr/bin/env bash
set -euo pipefail

mode=${1:?Use run.sh native or jittor}
case "$mode" in native|jittor) ;; *) exit 2 ;; esac
tool=$(cd "$(dirname "$0")" && pwd -P)
project=$(cd "$tool/../.." && pwd -P)
: "${SWIFT_SOURCE:?Set the pinned MS-Swift checkout}"
: "${MINI_MODEL_DIR:?Set the MiniCPM-V-4.6 model snapshot}"
: "${MINI_PYTHON:?Set the Python executable for the selected runtime}"
: "${MINI_OUTPUT:?Set a new result directory outside the checkout}"
: "${CUDA_VISIBLE_DEVICES:?Select exactly one allocated RTX 4090}"
for path in "$SWIFT_SOURCE" "$MINI_MODEL_DIR" "$MINI_PYTHON" "$MINI_OUTPUT"; do
    [[ $path = /* ]] || { echo "Expected an absolute path: $path" >&2; exit 2; }
done
[[ $CUDA_VISIBLE_DEVICES != *,* ]]
out_parent=$(cd "$(dirname "$MINI_OUTPUT")" && pwd -P)
case "$out_parent/" in "$project/"*) echo "Keep results outside the checkout." >&2; exit 2 ;; esac

test "$(git -C "$SWIFT_SOURCE" rev-parse HEAD)" = ff5128777dd3dc5538f1a95fbcc29442c327d7d2
git -C "$SWIFT_SOURCE" diff --quiet HEAD --
(cd "$MINI_MODEL_DIR" && sha256sum -c "$tool/model.sha256")
mkdir "$MINI_OUTPUT"
export MINI_ALLOCATED_GPU="$CUDA_VISIBLE_DEVICES"
export MINI_PYTHON MINI_MODEL_DIR MINI_OUTPUT
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$SWIFT_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$tool/bin:$(dirname "$MINI_PYTHON"):$PATH"
unset MINI_EXTERNAL_PLUGIN MINI_DEPTHWISE_PLUGIN JITTOR_TORCH_SHIM JT_USE_CUDA JITTOR_CUDA_WHEEL_DISABLE
if [[ $mode == native ]]; then
    unset CUDA_LAUNCH_BLOCKING
fi

if [[ $mode == jittor ]]; then
    : "${JITTOR_FLASH_ATTN_JITTOR_SRC:?Set the pinned FlashAttention checkout}"
    : "${CUDA_HOME:?Set the CUDA 13 toolkit directory}"
    : "${MINI_CUDA_RUNTIME_LIB:?Set the CUDA runtime library directory}"
    [[ $JITTOR_FLASH_ATTN_JITTOR_SRC = /* && $CUDA_HOME = /* && $MINI_CUDA_RUNTIME_LIB = /* ]]
    [[ $(git -C "$JITTOR_FLASH_ATTN_JITTOR_SRC" rev-parse HEAD) == 060c9188beec3a8b62b33a3bfa6d5d2d44975fab ]]
    git -C "$JITTOR_FLASH_ATTN_JITTOR_SRC" diff --quiet HEAD --
    [[ $(git -C "$JITTOR_FLASH_ATTN_JITTOR_SRC/csrc/cutlass" rev-parse HEAD) == dc4817921edda44a549197ff3a9dcf5df0636e7b ]]
    test -x "$CUDA_HOME/bin/nvcc"
    test -d "$MINI_CUDA_RUNTIME_LIB"
    scratch=$(mktemp -d "${TMPDIR:-/tmp}/minicpmv-cuda.XXXXXX")
    base="$project/tools/task_qwen3_vl_cuda"
    core="$scratch/event-queue-core"
    shim="$scratch/mixed-jittor-shim"
    mkdir "$core" "$shim"
    "$MINI_PYTHON" "$base/stage_runtime.py" "$core"
    (
        cd "$core"
        if git apply --check "$base/compat-bootstrap.patch" 2>/dev/null; then
            git apply "$base/compat-bootstrap.patch"
        else
            git apply --reverse --check "$base/compat-bootstrap.patch"
        fi
        git apply "$base/mixed/runtime.patch"
        git apply "$project/tools/task_paddleocr_cuda/runtime.patch"
    )
    "$MINI_PYTHON" "$tool/parallel_flash_build.py" "$core"
    resources="$core/jittor/compat/shim/resources"
    ln -s "$resources/torch" "$shim/torch"
    for package in torchvision torchaudio torchdata flash_attn; do
        ln -s "$resources/stubs/$package" "$shim/$package"
    done
    "$MINI_PYTHON" "$tool/patch_vision.py" "$scratch"
    cp -R "$resources/torch_dist_info" "$shim/torch-2.11.0.dist-info"
    cp -R "$resources/flash_attn_dist_info" "$shim/flash_attn-2.7.4.post1.dist-info"
    mkdir "$shim/torchvision-2.11.0.dist-info"
    printf 'Metadata-Version: 2.1\nName: torchvision\nVersion: 2.11.0\nSummary: Torchvision API facade provided by Jittor compatibility\n' > "$shim/torchvision-2.11.0.dist-info/METADATA"
    printf 'torchvision\n' > "$shim/torchvision-2.11.0.dist-info/top_level.txt"
    export PYTHONPATH="$core:$shim:$PYTHONPATH"
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib:$MINI_CUDA_RUNTIME_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export LIBRARY_PATH="$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export JITTOR_HOME="$scratch/jittor-cache" XDG_CACHE_HOME="$scratch/cache"
    export JITTOR_TORCH_SHIM=1 JITTOR_TORCH_KEEP_HOME=1 JITTOR_TORCH_SKIP_EXT_BUILD=1 JITTOR_CUDA_WHEEL_STRICT=1
    export JT_BACKEND=cuda JT_USE_CUDA=1 JT_BUILD_USE_MPI=0 JT_BUILD_USE_MKL=0 JT_BUILD_USE_NCCL=0
    export JT_ASYNC_EXECUTION=0 JT_BUILD_CUDA_ARCHS=89 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=8
    export CUDA_LAUNCH_BLOCKING=1 MINICPM_FLASH_COMPILE_JOBS=4
    export no_fuse=1 reuse_dying_inputs=0 auto_flush_ops=0 auto_flush_bytes=0 auto_graph_replay=0
    export LD_PRELOAD="$CUDA_HOME/lib/libnvrtc.so.13${LD_PRELOAD:+:$LD_PRELOAD}"
    export MINI_DEPTHWISE_PLUGIN="$tool/depthwise_conv1d.py"
    export JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc" backend_fallback=error
    export JITTOR_FLASH_ATTN_JITTOR_SRC JITTOR_FLASH_ATTN_JITTOR_REQUIRED=1
    export JITTOR_FLASH_ATTN_HEAD_DIMS=64,96,128,256 JITTOR_FLASH_ATTN_DTYPES=bf16
    export MINI_EXTERNAL_PLUGIN="$tool/acceptance.py"
    export MINI_RECEIPT="$MINI_OUTPUT/training-runtime.json"
fi

preflight() {
    "$MINI_PYTHON" - "$mode" <<'PY'
import sys

import peft
import torch
import torchvision
import transformers
from transformers.models.minicpmv4_6 import MiniCPMV4_6ForConditionalGeneration

assert transformers.__version__ == "5.7.0"
assert peft.__version__ == "0.18.1"
assert torch.cuda.device_count() == 1
device = torch.cuda.get_device_name(0)
assert device.endswith("RTX 4090"), device
if sys.argv[1] == "jittor":
    import jittor

    assert isinstance(torch.empty(1, device="cuda"), jittor.Var)
else:
    assert torch.__version__ == "2.11.0+cu130"
    assert torchvision.__version__ == "0.26.0+cu130" and torchvision.extension._has_ops()
print(torch.__version__, torchvision.__version__, transformers.__version__, peft.__version__, device)
PY
}
if preflight > "$MINI_OUTPUT/preflight.log" 2>&1; then
    :
else
    status=$?
    if [[ $mode == jittor && $status == 3 ]] &&
       grep -qF "jit_utils was rebuilt and cannot be reloaded" "$MINI_OUTPUT/preflight.log"; then
        preflight > "$MINI_OUTPUT/preflight-rebuilt.log" 2>&1
    else
        exit "$status"
    fi
fi
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv -l 1 > "$MINI_OUTPUT/gpu.csv" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
cd "$MINI_OUTPUT"
bash "$SWIFT_SOURCE/examples/models/minicpmv/train.sh" > "$MINI_OUTPUT/train.log" 2>&1
"$MINI_PYTHON" - "$MINI_OUTPUT" "$tool" <<'PY'
import json
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[2])
from compare import metrics

root = Path(sys.argv[1])
state_path, = (root / "output").glob("*/checkpoint-1250/trainer_state.json")
state = json.loads(state_path.read_text())
metrics(state, 1250)
(root / "trainer_state.json").write_text(json.dumps(state, indent=2, allow_nan=False) + "\n")
PY
