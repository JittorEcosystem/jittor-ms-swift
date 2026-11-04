#!/bin/bash
#SBATCH --job-name=cuda18-test-audit
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-18/test-acceptance-20261104/slurm-%j.log
set -euo pipefail

task=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-18/test-acceptance-20261104
repo="$task/repository-snapshot"
run="$task/runs/$SLURM_JOB_ID"
state=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
python="$state/envs/formal-candidate/bin/python"
swift="$state/sources/swift-git-ff512877"
mkdir -p "$run"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
# The upstream InferEngine unit cases use stock Swift behavior. Do not inherit
# the task shell's Torch shim here: that triggers an unrelated cold Jittor build.
unset JITTOR_COMPAT_SOURCE JITTOR_TORCH_SHIM JITTOR_TORCH_INDEPENDENT JITTOR_HOME
export CUDA18_RUN_151817="$state/tasks/CUDA-18/runs/reward-serving-151817"

{
  printf 'job_id=%s\nnode=%s\nslurm_node=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$SLURMD_NODENAME"
  printf 'python=%s\n' "$python"
  "$python" -V
  "$python" -m pip show ms_swift jittor jittor-compat pytest
  printf 'repository_commit='; cat "$task/NEW_REPOSITORY_COMMIT"
  printf 'swift_source_commit='; git -C "$swift" rev-parse HEAD
  printf 'core_direct_url='; cat "$state/envs/formal-candidate/lib/python3.11/site-packages/jittor-2.0.2.dist-info/direct_url.json"
  printf 'compat_direct_url='; cat "$state/envs/formal-candidate/lib/python3.11/site-packages/jittor_compat-2.0.2.dist-info/direct_url.json"
  printf 'slurm_gpus=%s\n' "${SLURM_GPUS_ON_NODE:-unknown}"
  nvidia-smi -L
  sha256sum "$swift/tests/infer/test_infer_engine.py" \
    "$repo/tests/test_reward_model_acceptance.py" \
    "$repo/examples/infer/demo_reward_model.py" \
    "$repo/examples/deploy/reward_model/server.sh" \
    "$repo/examples/deploy/reward_model/client.py"
} > "$run/runtime.txt" 2>&1

cd "$repo"
set +e
"$python" -m pytest -q \
  "$swift/tests/infer/test_infer_engine.py::TestInferEngine::test_stream_error_is_raised_in_strict_mode" \
  "$swift/tests/infer/test_infer_engine.py::TestInferEngine::test_stream_error_ends_iteration_in_non_strict_mode" \
  > "$run/official-test.log" 2>&1
official_rc=$?
CUDA18_RUN_151817="$CUDA18_RUN_151817" "$python" -m unittest discover -s tests -p test_reward_model_acceptance.py -v \
  > "$run/regression-test.log" 2>&1
regression_rc=$?
set -e
printf '%s\n' "$official_rc" > "$run/official-exit-code.txt"
printf '%s\n' "$regression_rc" > "$run/regression-exit-code.txt"
cat "$run/official-test.log"
cat "$run/regression-test.log"
sha256sum "$run/runtime.txt" "$run/official-test.log" "$run/regression-test.log" > "$run/log-hashes.txt"
if [[ "$official_rc" != 0 ]]; then exit "$official_rc"; fi
exit "$regression_rc"
