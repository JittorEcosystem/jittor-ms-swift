#!/usr/bin/env bash
set -euo pipefail
set -x
trap 'rc=$?; echo "ERROR rc=$rc line=$LINENO command=$BASH_COMMAND" >&2' ERR

state=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
task="$state/tasks/CUDA-20"
core_root="$task/source-diagnostic-hold-mismatch"
swift_root="$state/sources/swift-git-ff512877"
test_source="$state/source-audit/CUDA-20/test-acceptance/immutable-replay-155228-155xxx"
runner="$state/source-audit/CUDA-20/test-acceptance/run_official_lora_test.py"
hold_check="$state/source-audit/CUDA-20/test-acceptance/plan-hold-unwind-check.py"
test_file="$swift_root/tests/deploy/test_logprobs.py"
model="$state/tasks/CUDA-05/output-final/model"
adapter="$state/tasks/CUDA-05/output-final/jittor/continuous/trainer/checkpoint-3"
candidate="$state/envs/formal-candidate/bin/python"
step_id="${SLURM_STEP_ID:?missing SLURM_STEP_ID}"
parent_job_id="${SLURM_JOB_ID:?missing SLURM_JOB_ID}"
cache_key="cuda20-root-pin-clean-${parent_job_id}"
run="$task/runs/root-pin-clean-${parent_job_id}-${step_id}"
scratch_parent="${SLURM_TMPDIR:-/tmp}"
mkdir -p "$run" "$task/logs"
exec > >(tee "$run/step.log") 2>&1
scratch="$(mktemp -d "${scratch_parent%/}/cuda20-lifetime-handoff.XXXXXX")"
cleanup() {
  local rc=$?
  trap - EXIT
  if [[ -n "${scratch:-}" && -d "$scratch" ]]; then
    { printf 'scratch=%s\n' "$scratch"; du -sh "$scratch"; df -hT "$scratch" "$task"; } > "$run/scratch-cleanup.txt" 2>&1
    rm -rf -- "$scratch"
  fi
  exit "$rc"
}
trap cleanup EXIT

export HOME="$scratch/home" TMPDIR="$scratch/tmp" XDG_CACHE_HOME="$scratch/xdg"
export HF_HOME="$scratch/hf" TRANSFORMERS_CACHE="$scratch/hf/transformers" MODELSCOPE_CACHE="$scratch/modelscope"
export JITTOR_HOME="$task/cache/$cache_key"
export PYTHONPATH="$core_root/python:$swift_root:$test_source${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTEST_ADDOPTS=''
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
export JT_BUILD_CUDA_ARCHS=89 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CACHE_NAME="$cache_key"
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset HTTPS_PROXY HTTP_PROXY ALL_PROXY JITTOR_COMPAT_SOURCE JITTOR_TORCH_INDEPENDENT
unset CUDA_LAUNCH_BLOCKING JT_SYNC_RUN JT_TRACE_PY_VAR JT_SYNC trace_py_var
unset JT_TRACE_PLAN_LIFETIME JT_TRACE_INVALID_EXEC_ROOT JT_TRACE_EXEC_PLAN_EDGES JT_TRACE_NODE_LIFETIME
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME" "$MODELSCOPE_CACHE"
cd "$scratch"

test -n "${CUDA_VISIBLE_DEVICES:-}"
printf 'job_id=%s step_id=%s node=%s cuda_visible_devices=%s\n' "$parent_job_id" "$step_id" "$(hostname)" "$CUDA_VISIBLE_DEVICES"
test -x "$candidate" && test -s "$runner" && test -s "$hold_check" && test -d "$core_root/python/jittor"
test "$(sha256sum "$runner" | cut -d' ' -f1)" = cfd4c51081d0455a974e1a0c569c3212af3176235a37a1822b1ad862b990bfdd
test "$(git -C "$core_root" rev-parse HEAD)" = fa124604ffbca11ec2236b647d0725621d5b1298
test "$(sha256sum "$core_root/src/core/exec_plan.cc" | cut -d' ' -f1)" = b29ea807c6cb95e9169ad0af737af9ef2bef7ac8e4a70b20c8be8367fa367bab
test "$(sha256sum "$core_root/src/core/exec_plan.h" | cut -d' ' -f1)" = 4fc0c6c7b9070ce50bd3c03f396c593ed20d12015807b40383febc266260c0b7
test "$(sha256sum "$core_root/src/core/fused_op.cc" | cut -d' ' -f1)" = 9d48d06b20744593b1f5713d6ca1c0fea1aad23c927d3b0279a8c539be42555e
test "$(sha256sum "$core_root/src/core/node.cc" | cut -d' ' -f1)" = 87d9aac8e6732f5bc7ee075a5fa814a26afb527e1035623187f4d37c977552e8
test "$(sha256sum "$core_root/src/core/node.h" | cut -d' ' -f1)" = 1c6477b2719d8a44ed6f706109dd357ac043138e25ad318808810326b0480d07
test "$(sha256sum "$core_root/src/core/executor.cc" | cut -d' ' -f1)" = de563465d40e8fadd74b41e31414326c9e35d13acaada3b5292491c8cea08989
test "$(sha256sum "$core_root/src/core/var.h" | cut -d' ' -f1)" = 5b6a3b83bda85da1f14d6ebe2f2495fbefd03615d5d82ea7c15afde1c1eed999
test "$(sha256sum "$core_root/src/core/exec_runner.cc" | cut -d' ' -f1)" = b3065976ed103f394ef3dc0d4db65a0272ba5eb766969801142dd141763e0d21
test "$(git -C "$swift_root" rev-parse HEAD)" = ff5128777dd3dc5538f1a95fbcc29442c327d7d2
test "$(sha256sum "$test_file" | cut -d' ' -f1)" = 83bdb395a9dfe64b6cd4c54beb1c12bb5896f3d4a9541d235e25f22a5acf4c93
test -s "$model/config.json" && test -s "$adapter/adapter_model.safetensors"
{
  printf 'job_id=%s\nstep_id=%s\nnode=%s\ncuda_visible_devices=%s\n' "$SLURM_JOB_ID" "$step_id" "$(hostname)" "$CUDA_VISIBLE_DEVICES"
  printf 'source_base='; git -C "$core_root" rev-parse HEAD
  printf 'source_patch_sha256='; git -C "$core_root" diff -- src/core/exec_plan.cc src/core/exec_plan.h src/core/executor.cc src/core/fused_op.cc src/core/node.cc src/core/node.h | sha256sum
  sha256sum "$core_root/src/core/exec_plan.cc" "$core_root/src/core/exec_plan.h" "$core_root/src/core/executor.cc" "$core_root/src/core/exec_runner.cc" "$core_root/src/core/fused_op.cc" "$core_root/src/core/node.cc" "$core_root/src/core/node.h" "$core_root/src/core/var.h"
  printf 'hold_unwind_check_sha256='; sha256sum "$hold_check"
  printf 'runner_sha256='; sha256sum "$0"
  printf 'swift_commit='; git -C "$swift_root" rev-parse HEAD
  printf 'official_test_sha256='; sha256sum "$test_file"
  printf 'cache_root=%s\nbuild_cache_name=%s\n' "$JITTOR_HOME" "$JT_BUILD_CACHE_NAME"
  date -Is; df -hT "$scratch" "$task"; nvidia-smi
} > "$run/runtime.txt" 2>&1

# Give the coordinator time to acquire the exact cache-root lease after the
# pool manager assigns this Slurm step ID and before Python imports Jittor.
sleep 30
"$candidate" - <<'PY' > "$run/python-identity.txt" 2>&1
import importlib.metadata as md, pathlib, sys, jittor, jittor_core
print('jittor_module=' + jittor.__file__)
assert '/tasks/CUDA-20/source-diagnostic-hold-mismatch/python/jittor/' in jittor.__file__, jittor.__file__
core = pathlib.Path(jittor_core.__file__).resolve()
print('jittor_core_module=' + str(core))
assert pathlib.Path(__import__('os').environ['JITTOR_HOME']).resolve() in core.parents, core
mapped = [line.split()[-1] for line in open('/proc/self/maps') if line.rstrip().endswith(str(core))]
assert mapped, f'compiled core is not loaded: {core}'
print('jittor_core_mapped=' + str(mapped[0]))
print('installed_jittor_version=' + md.version('jittor'))
print('installed_jittor_direct_url=' + str(md.distribution('jittor').read_text('direct_url.json')))
PY
core_so="$(find "$JITTOR_HOME" -type f -name 'jittor_core*.so' -print -quit)"
test -s "$core_so"
case "$(realpath "$core_so")" in "$JITTOR_HOME"/*) ;; *) exit 1 ;; esac
strings "$core_so" > "$scratch/core.strings"
grep -Fq 'batch_hold.size() == plan.all_vars.size()' "$scratch/core.strings"
sha256sum "$core_so" > "$run/compiled-core.sha256"

JT_TRACE_PLAN_LIFETIME=1 "$candidate" -u "$hold_check" > "$run/hold-unwind.log" 2>&1
grep -q 'exec_plan_hold_acquired' "$run/hold-unwind.log"
grep -q 'exec_plan_hold_exception_unwind' "$run/hold-unwind.log"
grep -Eq 'exec_plan_hold_release .*batch_vars_remaining= *0 .*weak_op_anchors_remaining= *0' "$run/hold-unwind.log"
grep -q 'plan_hold_exception_recovered=true' "$run/hold-unwind.log"

set +e
"$candidate" -u "$runner" --swift-root "$swift_root" --model "$model" --adapter "$adapter" \
  --receipt "$run/test-receipt.json" --server-receipt "$run/server-runtime.json" --adapter-name lora1 \
  > "$run/pytest.log" 2>&1
rc=$?
set -e
printf '%s\n' "$rc" > "$run/exit-code.txt"
exit "$rc"
