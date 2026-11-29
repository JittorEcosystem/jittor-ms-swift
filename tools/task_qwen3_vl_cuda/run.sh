#!/usr/bin/env bash
set -euo pipefail
umask 077
case "${1-}:${2-}" in
    mixed:native|mixed:candidate) recipe=mixed; ranks=2; model=Qwen3-VL-4B-Instruct ;;
    zero3:native|zero3:candidate) recipe=zero3; ranks=4; model=Qwen3-VL-30B-A3B-Instruct ;;
    *) printf 'Usage: %s {mixed|zero3} {native|candidate}\n' "$0" >&2; exit 2 ;;
esac
mode=$2
tool=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$tool/../.." && pwd -P)
: "${SWIFT_SOURCE:?Set the pinned MS-Swift checkout}"
: "${MODEL_DIR:?Set the verified original model snapshot}"
: "${RESULT_DIR:?Set a new directory for logs and checkpoints}"
: "${TRAIN_CACHE:?Set a prepared task cache with modelscope/ and huggingface/}"
: "${CUDA_HOME:?Set the CUDA 13 toolkit root}"
for path in "$SWIFT_SOURCE" "$MODEL_DIR" "$RESULT_DIR" "$TRAIN_CACHE" "$CUDA_HOME"; do
    [[ "$path" == /* ]] || { printf 'Expected an absolute path: %s\n' "$path" >&2; exit 2; }
done
parent=$(cd "$(dirname "$RESULT_DIR")" && pwd -P)
[[ "$parent/" != "$repo/"* ]]
test "$(git -C "$SWIFT_SOURCE" rev-parse HEAD)" = ff5128777dd3dc5538f1a95fbcc29442c327d7d2
git -C "$SWIFT_SOURCE" diff --quiet HEAD --
case "$recipe" in
    mixed) hash=e2ad5b6687829858fde5d929ad2e44668f3b0b851ad821e64219815bcece2ad2 ;;
    zero3) hash=f5be1860b6ca332eac86284445fb051f7e982554c01fcf6f39b324ad24222dba ;;
esac
printf '%s  %s\n' "$hash" "$SWIFT_SOURCE/examples/models/qwen3_vl/$recipe.sh" | sha256sum -c -
test -s "$MODEL_DIR/config.json"
mkdir "$RESULT_DIR"
RUN_ROOT=$(mktemp -d "${TMPDIR:-/tmp}/qwen3-vl-$recipe.XXXXXXXX")
export RUN_ROOT RESULT_DIR
export TRAINING_PYTHON
TRAINING_PYTHON=$(command -v "${PYTHON:-python}")
mkdir -p "$RUN_ROOT/bin" "$RUN_ROOT/home" "$RUN_ROOT/tmp" "$RUN_ROOT/models/Qwen" "$RUN_ROOT/nccl-lib"
export TMPDIR="$RUN_ROOT/tmp" XDG_CACHE_HOME="$RUN_ROOT/cache" TRITON_CACHE_DIR="$RUN_ROOT/triton"
export HF_HOME="$TRAIN_CACHE/huggingface" MODELSCOPE_CACHE="$TRAIN_CACHE/modelscope"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export PYTHONPYCACHEPREFIX="$RUN_ROOT/pycache" DS_ACCELERATOR=cuda
export PATH="$RUN_ROOT/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
if [[ "$recipe" == zero3 ]]; then
    mkdir "$RUN_ROOT/swift" "$RUN_ROOT/models/Qwen/$model"
    git -C "$SWIFT_SOURCE" archive HEAD | tar -xf - -C "$RUN_ROOT/swift"
    (cd "$RUN_ROOT/swift"; git apply --check "$tool/swift-router-logits.patch"; git apply "$tool/swift-router-logits.patch")
    export SWIFT_SOURCE="$RUN_ROOT/swift"
    for asset in "$MODEL_DIR"/*; do
        [[ ${asset##*/} == config.json ]] || ln -s "$asset" "$RUN_ROOT/models/Qwen/$model/"
    done
    install -m 600 "$tool/zero3-runtime-config.json" "$RUN_ROOT/models/Qwen/$model/config.json"
else
    ln -s "$MODEL_DIR" "$RUN_ROOT/models/Qwen/$model"
fi
if [[ "$mode" == candidate ]]; then
    : "${JITTOR_FLASH_ATTN_JITTOR_SRC:?Set the verified official FlashAttention source}"
    : "${NCCL_ROOT:?Set the NCCL headers and library root}"
    test -r "$NCCL_ROOT/include/nccl.h"
    test -r "$NCCL_ROOT/lib/libnccl.so.2"
    ln -s "$NCCL_ROOT/lib/libnccl.so.2" "$RUN_ROOT/nccl-lib/libnccl.so"
    export nccl_include_path="$NCCL_ROOT/include" nccl_lib_path="$RUN_ROOT/nccl-lib"
    export LD_LIBRARY_PATH="$NCCL_ROOT/lib:$LD_LIBRARY_PATH"
    mkdir "$RUN_ROOT/event-queue-core"
    "$TRAINING_PYTHON" "$tool/stage_runtime.py" "$RUN_ROOT/event-queue-core"
    (
        cd "$RUN_ROOT/event-queue-core"
        if git apply --check "$tool/compat-bootstrap.patch" 2>/dev/null; then
            git apply "$tool/compat-bootstrap.patch"
        else
            git apply --reverse --check "$tool/compat-bootstrap.patch"
        fi
        git apply --check "$tool/$recipe/runtime.patch"
        git apply "$tool/$recipe/runtime.patch"
    )
    cp -R "$tool/$recipe/compat-candidate" "$RUN_ROOT/"
    cp -R "$tool/jittor_adapters" "$RUN_ROOT/compat-candidate/"
    cp "$tool/$recipe/$recipe-jittor-rank.py" "$RUN_ROOT/"
    install -m 700 "$tool/dataset-cpu-python" "$RUN_ROOT/dataset-cpu-python"
    mkdir "$RUN_ROOT/mixed-jittor-shim"
    cp -R "$tool/flash_attn-2.7.4.post1.dist-info" "$RUN_ROOT/mixed-jittor-shim/"
    ln -s "$RUN_ROOT/event-queue-core/jittor/compat/shim/resources/stubs/flash_attn" "$RUN_ROOT/mixed-jittor-shim/"
    export HOME="$RUN_ROOT/home" JITTOR_HOME="$RUN_ROOT/jittor-cache"
    export JITTOR_TORCH_SHIM=1 JITTOR_TORCH_KEEP_HOME=1 JITTOR_TORCH_SKIP_EXT_BUILD=1
    export JITTOR_CUDA_WHEEL_DISABLE=1 JT_BACKEND=cuda JT_USE_CUDA=1 JT_BUILD_USE_MPI=0 JT_BUILD_USE_MKL=0
    export JT_BUILD_CUDA_ARCHS=89 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=6 backend_fallback=error
    export nvcc_path="$CUDA_HOME/bin/nvcc" JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc"
    export JITTOR_FLASH_ATTN_JITTOR_SRC JITTOR_FLASH_ATTN_JITTOR_REQUIRED=1 JITTOR_FLASH_ATTN_DTYPES=bf16
    export PYTHONPATH="$RUN_ROOT/event-queue-core:$RUN_ROOT/mixed-jittor-shim:$RUN_ROOT/compat-candidate:$SWIFT_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
    if [[ "$recipe" == mixed ]]; then
        export async_execution=0 JITTOR_FLASH_ATTN_HEAD_DIMS=64,128
    else
        export JITTOR_FLASH_ATTN_HEAD_DIMS=96,128
        cp "$tool/zero3-sequential-offload.json" "$RUN_ROOT/"
    fi
    export TRAINING_RECIPE="$recipe"
    cat > "$RUN_ROOT/bin/swift" <<'LAUNCH'
#!/usr/bin/env bash
set -euo pipefail
[[ "$1" == sft ]]
shift
args=("$@")
if [[ "$TRAINING_RECIPE" == zero3 ]]; then
    for ((i=0; i+1<${#args[@]}; i++)); do
        if [[ "${args[i]}" == --deepspeed && "${args[i+1]}" == zero3 ]]; then
            args[i+1]="$RUN_ROOT/zero3-sequential-offload.json"
        fi
    done
fi
exec "$TRAINING_PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NPROC_PER_NODE" "$RUN_ROOT/$TRAINING_RECIPE-jittor-rank.py" "${args[@]}"
LAUNCH
else
    unset JITTOR_TORCH_SHIM JT_USE_CUDA
    export PYTHONPATH="$SWIFT_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
    cat > "$RUN_ROOT/bin/swift" <<'LAUNCH'
#!/usr/bin/env bash
exec "$TRAINING_PYTHON" -m swift.cli.main "$@"
LAUNCH
fi
chmod 700 "$RUN_ROOT/bin/swift"
cd "$RUN_ROOT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader >"$RESULT_DIR/devices.txt"
"$TRAINING_PYTHON" "$tool/preflight.py" "$recipe" "$mode" "$ranks" >"$RESULT_DIR/preflight.log" 2>&1
status=0
bash "$tool/$recipe/$mode.sh" >"$RESULT_DIR/training.log" 2>&1 || status=$?
printf '%s\n' "$status" >"$RESULT_DIR/exit.status"
exit "$status"
