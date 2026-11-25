#!/usr/bin/env bash
set -euo pipefail
# Run inside an allocation with one NVIDIA GPU and an activated Python 3.11 environment.
: "${JITTOR_COMPAT_SOURCE:?Set the path to the pinned Jittor source checkout}"
: "${SWIFT_SOURCE:?Set the path to the tested Swift source checkout}"
: "${VLLM_WHEEL:?Set the path to the official vLLM 0.11.0 wheel}"
: "${QWEN3_MODEL:?Set the path to the local Qwen3-8B model snapshot}"
: "${RESULT_DIR:?Set an absolute path to a new evidence directory outside the checkout}"
tool=$(cd "$(dirname "$0")" && pwd)
for path in "$JITTOR_COMPAT_SOURCE" "$SWIFT_SOURCE" "$VLLM_WHEEL" "$QWEN3_MODEL" "$RESULT_DIR"; do
    [[ "$path" = /* ]] || { printf 'Expected absolute path, got %s\n' "$path" >&2; exit 2; }
done
audit="$tool/../../docs/cuda-evidence/qwen3-reasoning-parser-200537/audit"
commit=77f8514f7f355cf436d64ea531a37791dc9f29fd
test "$(git -C "$JITTOR_COMPAT_SOURCE" rev-parse HEAD)" = "$commit"
test -z "$(git -C "$JITTOR_COMPAT_SOURCE" status --porcelain --untracked-files=no)"
test "$(git -C "$SWIFT_SOURCE" rev-parse "HEAD^{tree}")" = 0fad9fd619aab1b72994b9b945f323d85d53b960
test -z "$(git -C "$SWIFT_SOURCE" status --porcelain --untracked-files=no)"
original="$SWIFT_SOURCE/examples/infer/demo_vllm_reasoning_parser.py"
printf '%s  %s\n' 91a9cedc6c4c81e615e3ca38cfd3470d4c2712ca77c1bc0d15ca277a005f42a1 "$original" | sha256sum -c -
(cd "$QWEN3_MODEL" && sha256sum -c "$tool/model.sha256")
mkdir "$RESULT_DIR"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/qwen3-parser.XXXXXX")
QWEN3_FX_GRAPH="$scratch/qwen3-fx-graph.json"
gzip -dc "$tool/qwen3-fx-graph.json.gz" > "$QWEN3_FX_GRAPH"
mkdir -p "$scratch/Qwen" "$scratch/tmp" "$scratch/home"
ln -s "$QWEN3_MODEL" "$scratch/Qwen/Qwen3-8B"
export HOME="$scratch/home" TMPDIR="$scratch/tmp" JITTOR_HOME="$scratch/jittor"
export XDG_CACHE_HOME="$scratch/xdg" TRITON_CACHE_DIR="$scratch/triton" VLLM_CACHE_ROOT="$scratch/vllm"
export JITTOR_TORCH_PROJECT_ROOT="$scratch" JITTOR_TORCH_RUNTIME_ROOT="$scratch/shim-runtime"
export JITTOR_TORCH_CACHE_ROOT="$scratch/shim-cache"
export JITTOR_TORCH_SHIM=1 JITTOR_TORCH_ALLOW_STUB=0 JT_USE_CUDA=1 use_cuda=1
export JT_BUILD_CUDA_ARCHS=89 JT_USE_PARALLEL_OP_COMPILER=0 JT_CUDA_KERNEL_MATH=strict
export auto_graph_replay=0 backend_fallback=error JT_VLLM_OBSERVED_COMPILE=1
export VLLM_USE_V1=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export JITTOR_COMPAT_DEBUG=1 JITTOR_COMPAT_ROOT="$JITTOR_COMPAT_SOURCE/python/jittor"
export BERT_COMPAT_SOURCE="$JITTOR_COMPAT_ROOT" BERT_COMPAT_SOURCE_COMMIT="$commit"
export BERT_RUN_DIR="$RESULT_DIR" BERT_DIAG_NAME=official-parser PYTHONDONTWRITEBYTECODE=1
PYTHONPATH="$JITTOR_COMPAT_SOURCE/adapters" python -S -m jittor_adapters.vllm.observed \
    "$VLLM_WHEEL" "$scratch/vllm-source" > "$RESULT_DIR/adapter-prepare.log" 2>&1
export PYTHONPATH="$audit:$JITTOR_COMPAT_SOURCE/python:$JITTOR_COMPAT_SOURCE/adapters:$scratch/vllm-source:$SWIFT_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$RESULT_DIR/device.txt"
cd "$scratch"
rc=0
python "$tool/entry.py" "$QWEN3_FX_GRAPH" "$original" "$RESULT_DIR" > "$RESULT_DIR/official-parser.log" 2>&1 || rc=$?
printf '%s\n' "$rc" > "$RESULT_DIR/exit-code.txt"
python -S "$audit/../check_original_parser_v2.py" "$RESULT_DIR" "$rc" > "$RESULT_DIR/acceptance.json"
