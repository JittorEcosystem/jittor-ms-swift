#!/usr/bin/env bash
set -euo pipefail
mode=${1:?Choose native or jittor}
case "$mode" in native|jittor) ;; *) exit 2 ;; esac
tool=$(cd "$(dirname "$0")" && pwd)
: "${SWIFT_SOURCE:?Set the pinned Swift checkout}"
: "${MLLM_MODEL_DIR:?Set the verified Qwen2.5-Omni-7B snapshot}"
: "${MLLM_VALIDATION_CSV:?Set the original validation CSV}"
: "${MLLM_VALIDATION_ZIP:?Set the original validation WAV archive}"
: "${MLLM_WEATHER_AUDIO:?Set the original weather.wav}"
: "${RESULT_DIR:?Set a new absolute evidence directory outside the checkout}"
for path in "$SWIFT_SOURCE" "$MLLM_MODEL_DIR" "$MLLM_VALIDATION_CSV" "$MLLM_VALIDATION_ZIP" "$MLLM_WEATHER_AUDIO" "$RESULT_DIR"; do
    [[ "$path" = /* ]] || { printf 'Expected an absolute path: %s\n' "$path" >&2; exit 2; }
done
project=$(cd "$tool/../.." && pwd -P)
result_parent=$(cd "$(dirname "$RESULT_DIR")" && pwd -P)
case "$result_parent/" in "$project/"*) printf 'Evidence belongs outside the checkout.\n' >&2; exit 2 ;; esac
[[ "$(git -C "$SWIFT_SOURCE" rev-parse HEAD)" == ff5128777dd3dc5538f1a95fbcc29442c327d7d2 ]]
git -C "$SWIFT_SOURCE" diff --quiet HEAD --
script="$SWIFT_SOURCE/examples/infer/demo_mllm.py"
printf '%s  %s\n' d7fdbeff50ea781d7919be2a889e8a6fb85e06e3741a4f2cea7ef92f7443d8c5 "$script" | sha256sum -c -
(cd "$MLLM_MODEL_DIR" && sha256sum -c "$tool/model.sha256")
printf '%s  %s\n' 800d1415f776e859724239fb099bc8a48f25fab6f634edadadf4fcfc1a4c20a7 "$MLLM_VALIDATION_ZIP" | sha256sum -c -
mkdir "$RESULT_DIR"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/mllm-dual-cuda.XXXXXX")
mkdir -p "$scratch/Qwen" "$scratch/tmp"
ln -s "$MLLM_MODEL_DIR" "$scratch/Qwen/Qwen2.5-Omni-7B"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export PYTHONPYCACHEPREFIX="$scratch/pycache"
export TMPDIR="$scratch/tmp" HF_HOME="$scratch/hf" MODELSCOPE_CACHE="$scratch/modelscope" USE_HF=0
export MLLM_VALIDATION_CSV MLLM_VALIDATION_ZIP MLLM_WEATHER_AUDIO
export PYTHONPATH="$SWIFT_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$RESULT_DIR/devices.txt"
python=${PYTHON:-python}
cd "$scratch"
if [[ "$mode" == native ]]; then
    unset JITTOR_TORCH_SHIM JT_USE_CUDA
    "$python" "$tool/dense_gate.py" native "$RESULT_DIR" > "$RESULT_DIR/dense.log" 2>&1
    "$python" "$tool/native.py" "$script" "$RESULT_DIR/result.json" > "$RESULT_DIR/stdout.log" 2> "$RESULT_DIR/stderr.log"
    exit
fi
: "${JITTOR_COMPAT_SOURCE:?Set the pinned Jittor checkout}"
: "${JITTOR_FLASH_ATTN_JITTOR_SRC:?Set the pinned FlashAttention v2 source including CUTLASS}"
: "${CUDA_HOME:?Set the CUDA 13 toolkit root}"
: "${MLLM_NATIVE_RECEIPT:?Set the absolute native result.json path}"
[[ "$JITTOR_COMPAT_SOURCE" = /* && "$JITTOR_FLASH_ATTN_JITTOR_SRC" = /* && "$CUDA_HOME" = /* && "$MLLM_NATIVE_RECEIPT" = /* ]]
[[ "$(git -C "$JITTOR_COMPAT_SOURCE" rev-parse HEAD)" == b5daf8da0e06a63a0617f893727810cc3c357681 ]]
git -C "$JITTOR_COMPAT_SOURCE" diff --quiet HEAD --
[[ "$(git -C "$JITTOR_FLASH_ATTN_JITTOR_SRC" rev-parse HEAD)" == 060c9188beec3a8b62b33a3bfa6d5d2d44975fab ]]
test -d "$JITTOR_FLASH_ATTN_JITTOR_SRC/csrc/cutlass/include"
core="$scratch/core"
mkdir "$core" "$scratch/deps" "$scratch/home" "$scratch/jittor-cache"
git -C "$JITTOR_COMPAT_SOURCE" archive HEAD | tar -xf - -C "$core"
for patch in "$tool/patches/"*.patch; do
    (cd "$core" && git apply --check "$patch" && git apply "$patch")
done
transformers=$("$python" -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("transformers").origin).parent)')
cp -a "$transformers" "$scratch/deps/transformers"
"$python" "$tool/wire_pool.py" "$scratch/deps/transformers/models/qwen2_5_omni/modeling_qwen2_5_omni.py"
export HOME="$scratch/home" JITTOR_HOME="$scratch/jittor-cache"
export JITTOR_TORCH_SHIM=1 JITTOR_TORCH_KEEP_HOME=1 JITTOR_TORCH_SKIP_EXT_BUILD=1 JITTOR_CUDA_WHEEL_DISABLE=1
export JITTOR_TORCH_PROJECT_ROOT="$core" JITTOR_TORCH_RUNTIME_ROOT="$scratch/runtime"
export JT_BACKEND=cuda JT_USE_CUDA=1 JT_BUILD_USE_MPI=0 JT_BUILD_USE_MKL=0
export JT_BUILD_CUDA_ARCHS=89 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=6 backend_fallback=error
export nvcc_path="$CUDA_HOME/bin/nvcc" JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}" NVCC_PREPEND_FLAGS="-L$CUDA_HOME/lib"
export JITTOR_FLASH_ATTN_JITTOR_SRC JITTOR_FLASH_ATTN_JITTOR_REQUIRED=1
export JITTOR_FLASH_ATTN_HEAD_DIMS=64,128 JITTOR_FLASH_ATTN_DTYPES=bf16 MLLM_NATIVE_RECEIPT
PYTHONPATH="$core/python" "$python" -m jittor.compat.shim.deploy --target "$scratch/shim" > "$RESULT_DIR/shim.log" 2>&1
export PYTHONPATH="$scratch/shim:$core/python:$scratch/deps:$PYTHONPATH"
native_results=$(dirname "$MLLM_NATIVE_RECEIPT")
mkdir "$RESULT_DIR/dense"
for device in 0 1; do
    for length in 1 78; do
        cp "$native_results/dense-$device-$length.npy" "$RESULT_DIR/dense/"
    done
done
"$python" "$tool/strict_run.py" "$tool/dense_gate.py" jittor "$RESULT_DIR/dense" > "$RESULT_DIR/dense.log" 2>&1
mkdir "$scratch/tail"
ln -s "$scratch/Qwen" "$scratch/tail/Qwen"
cd "$scratch/tail"
MLLM_TAIL_GATE=1 "$python" "$tool/strict_run.py" "$tool/candidate.py" "$script" "$RESULT_DIR/tail.json" > "$RESULT_DIR/tail-stdout.log" 2> "$RESULT_DIR/tail-stderr.log"
"$python" "$tool/compare_audio.py" "$MLLM_NATIVE_RECEIPT" "$RESULT_DIR/tail.json" "$MLLM_VALIDATION_CSV" "$RESULT_DIR/tail-comparison.json" 960
cd "$scratch"
"$python" "$tool/strict_run.py" "$tool/candidate.py" "$script" "$RESULT_DIR/result.json" > "$RESULT_DIR/stdout.log" 2> "$RESULT_DIR/stderr.log"
"$python" "$tool/compare_audio.py" "$MLLM_NATIVE_RECEIPT" "$RESULT_DIR/result.json" "$MLLM_VALIDATION_CSV" "$RESULT_DIR/comparison.json"
