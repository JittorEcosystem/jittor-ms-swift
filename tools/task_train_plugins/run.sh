#!/usr/bin/env bash
set -euo pipefail

recipe=${1:?Pass loss-scale or phi4-tuner}
backend=${2:?Pass native or jittor}
: "${SWIFT_SOURCE:?Set the path to a checkout of the pinned Swift revision with the task patch applied}"
: "${MODEL_DIR:?Set the path to the official model snapshot}"
: "${RESULT_DIR:?Set the absolute path to a new directory outside the repository}"
tool=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$tool/../.." && pwd)
swift_rev=ff5128777dd3dc5538f1a95fbcc29442c327d7d2

check_patch() {
    local tree="$1" base="$2" patch="$3"
    git -C "$tree" merge-base --is-ancestor "$base" HEAD
    local actual
    actual=$(git -C "$tree" -c core.quotePath=true diff --binary "$base" | sha256sum | cut -d ' ' -f1)
    test "$actual" = "$(sha256sum "$patch" | cut -d ' ' -f1)"
}

case "$recipe" in
    loss-scale)
        archive=loss-scale-205134-205214
        script=loss_scale.sh
        script_hash=1cc1b9efa4785cbcf0331e77c99798993fff9e387e292a7afa49ef4ed75671a3
        core_base=cb4804ae17084e3c49189c0235773f64ab6b170f
        ;;
    phi4-tuner)
        : "${DATASET_DIR:?Set the path to the official LaTeX OCR dataset snapshot}"
        archive=phi4-tuner-cuda13
        script=tuner_phi4_mm.sh
        script_hash=feddd1d8fe5194a1602c24cefb1bb64f2ba855148033b58a323da0c6a951
        core_base=01d73a11c96e563519a03492720544fbce0eea33
        ;;
    *) printf 'Unknown recipe %s\n' "$recipe" >&2; exit 2 ;;
esac
evidence="$repo/docs/cuda-evidence/$archive"
for folder in "$SWIFT_SOURCE" "$MODEL_DIR" "$RESULT_DIR"; do
    [[ "$folder" = /* ]] || { printf 'Expected an absolute path: %s\n' "$folder" >&2; exit 2; }
done
result_parent=$(realpath -m "$RESULT_DIR")
[[ "$result_parent/" != "$repo/"* ]]
original="$SWIFT_SOURCE/examples/train/plugins/$script"
printf '%s  %s\n' "$script_hash" "$original" | sha256sum -c -
check_patch "$SWIFT_SOURCE" "$swift_rev" "$evidence/swift.patch"
(cd "$MODEL_DIR" && sha256sum -c "$evidence/model.sha256")
if [[ "$recipe" == phi4-tuner ]]; then
    [[ "$DATASET_DIR" = /* ]]
    (cd "$DATASET_DIR" && sha256sum -c "$evidence/dataset.sha256")
fi
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
    [[ "$RESUME_CHECKPOINT" = /* ]]
    for file in trainer_state.json optimizer.pt scheduler.pt rng_state.pth; do
        test -s "$RESUME_CHECKPOINT/$file"
    done
fi

case "$backend" in
    native)
        unset JITTOR_TORCH_SHIM JITTOR_TORCH_PROJECT_ROOT JT_USE_CUDA
        export PYTHONPATH="$SWIFT_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
        ;;
    jittor)
        : "${JITTOR_COMPAT_SOURCE:?Set the path to the tested Jittor checkout with the task patch applied}"
        [[ "$JITTOR_COMPAT_SOURCE" = /* ]]
        check_patch "$JITTOR_COMPAT_SOURCE" "$core_base" "$evidence/jittor.patch"
        export JITTOR_TORCH_SHIM=1 JITTOR_TORCH_PROJECT_ROOT="$JITTOR_COMPAT_SOURCE"
        export JITTOR_TORCH_SKIP_EXT_BUILD=1 JT_USE_CUDA=1 JT_BUILD_CUDA_ARCHS=89
        export JT_BACKEND_FALLBACK=error backend_fallback=error
        export PYTHONPATH="$SWIFT_SOURCE:$JITTOR_COMPAT_SOURCE/python:$JITTOR_COMPAT_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
        if [[ "$recipe" == phi4-tuner ]]; then
            export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
            export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"
            : "${JITTOR_FLASH_ATTN_JITTOR_SRC:?Set the official FlashAttention checkout with CUTLASS initialized}"
            fa_base=060c9188beec3a8b62b33a3bfa6d5d2d44975fab
            test "$(git -C "$JITTOR_FLASH_ATTN_JITTOR_SRC" rev-parse HEAD)" = "$fa_base"
            test -d "$JITTOR_FLASH_ATTN_JITTOR_SRC/csrc/cutlass/include"
            export JITTOR_FLASH_ATTN_JITTOR_REQUIRED=1
            export JITTOR_FLASH_ATTN_HEAD_DIMS=96,128 JITTOR_FLASH_ATTN_DTYPES=bf16
            export TORCH_CUDA_ARCH_LIST=8.9
        fi
        ;;
    *) printf 'Unknown backend %s\n' "$backend" >&2; exit 2 ;;
esac

mkdir "$RESULT_DIR"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/swift-plugin.XXXXXX")
mkdir -p "$scratch/LLM-Research" "$scratch/AI-ModelScope" "$scratch/tmp"
if [[ "$recipe" == phi4-tuner ]]; then
    ln -s "$MODEL_DIR" "$scratch/LLM-Research/Phi-4-multimodal-instruct"
    ln -s "$DATASET_DIR" "$scratch/AI-ModelScope/LaTeX_OCR"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1
fi
export TMPDIR="$scratch/tmp" PYTHONUNBUFFERED=1
export JITTOR_HOME="${JITTOR_HOME:-$scratch/jittor}"
gpu_allocation=${CUDA_VISIBLE_DEVICES:-0}
[[ "$gpu_allocation" != *,* ]]
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$RESULT_DIR/device.txt"

swift() {
    [[ "$1" == sft ]]
    shift
    local args=("$@") index output=false
    for ((index=0; index<${#args[@]}; index++)); do
        case "${args[index]}" in
            --model)
                if [[ "$recipe" == loss-scale ]]; then
                    args[index+1]="$MODEL_DIR"
                fi
                ;;
            --output_dir)
                args[index+1]="$RESULT_DIR/output"
                output=true
                ;;
        esac
    done
    if [[ "$output" == false ]]; then
        args+=(--output_dir "$RESULT_DIR/output")
    fi
    if [[ "$recipe" == loss-scale ]]; then
        args+=(--model_type qwen2 --template qwen2_5)
    fi
    if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
        args+=(--resume_from_checkpoint "$RESUME_CHECKPOINT")
    fi
    CUDA_VISIBLE_DEVICES="$gpu_allocation" python "$tool/entry.py" "$backend" "$recipe" \
        "$SWIFT_SOURCE/swift/cli/sft.py" "${args[@]}"
}

cd "$scratch"
rc=0
(source "$original") > "$RESULT_DIR/run.stdout.log" 2> "$RESULT_DIR/run.stderr.log" || rc=$?
printf '%s\n' "$rc" > "$RESULT_DIR/exit-code.txt"
exit "$rc"
