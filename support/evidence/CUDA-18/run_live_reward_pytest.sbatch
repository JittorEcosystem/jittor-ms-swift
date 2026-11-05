#!/bin/bash
#SBATCH --job-name=msw-c18-live-rm
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-18/test-acceptance-20261105/slurm-%j.log
set -euo pipefail

state=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
task="$state/tasks/CUDA-18"
run="$task/test-acceptance-20261105/runs/$SLURM_JOB_ID"
repo="$task/test-acceptance-20261104/repository-snapshot"
python="$state/envs/formal-candidate/bin/python"
oracle="$state/envs/oracle/bin/python"
model="$task/models/internlm2-1_8b-reward"
manifest="$task/test-acceptance-20261105/model-snapshot-manifest.tsv"
jittor_home="$task/test-acceptance-20261105/jittor-home-cuda12"
expected_cache_root="$jittor_home/.cache/jittor"
nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
sentencepiece_overlay="$task/test-acceptance-20261105/overrides/sentencepiece-0.2.0"
mkdir -p "$run" "$expected_cache_root"

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
unset JITTOR_HOME JITTOR_COMPAT_SOURCE JITTOR_TORCH_INDEPENDENT
export CUDA18_MODEL_PATH="$model"
export CUDA18_MODEL_REVISION=eba9b5440705a17171b98e729ffa4596b92f6885
export CUDA18_ORACLE_PYTHON="$oracle"
export CUDA18_JITTOR_HOME="$jittor_home"
export JT_BUILD_NVCC_PATH="$nvcc_path"
test -d "$sentencepiece_overlay/sentencepiece"
export PYTHONPATH="$sentencepiece_overlay${PYTHONPATH:+:$PYTHONPATH}"
test -x "$JT_BUILD_NVCC_PATH"

actual_cache_root="$(realpath -e "$expected_cache_root")"
test "$actual_cache_root" = "$expected_cache_root"
repo_commit="$(cat "$task/test-acceptance-20261104/NEW_REPOSITORY_COMMIT")"
test "$repo_commit" = "2df50e04aee9f4ec2d89944beb4f0baf35ab7eb2"
core_commit="$(grep -o '"commit_id": "[0-9a-f]*"' "$state/envs/formal-candidate/lib/python3.11/site-packages/jittor-2.0.2.dist-info/direct_url.json" | head -1 | cut -d '"' -f4)"
compat_commit="$(grep -o '"commit_id": "[0-9a-f]*"' "$state/envs/formal-candidate/lib/python3.11/site-packages/jittor_compat-2.0.2.dist-info/direct_url.json" | head -1 | cut -d '"' -f4)"
test "$core_commit" = "fa124604ffbca11ec2236b647d0725621d5b1298"
test "$compat_commit" = "f82913e38fbf0487e64a898449a75e1021e520c4"
build_key="core=$core_commit;compat=$compat_commit;python=3.11.15-cp311;cuda=12.2.140;nvcc=$nvcc_path;compiler=g++11.5.0;torch-shim=2.0.2;gpu=RTX4090;sm=89;flags=cuda_kernel_math-strict,cutt-0,nccl-0,parallel-op-compiler-0"
ready_file="$run/jit-ready.txt"
permission_file="$run/jit-cold-build-allowed"
warm_marker="$run/jit-warmup-complete"
prior_warm_marker="$task/test-acceptance-20261105/runs/157361/jit-warmup-complete"

tail -n +7 "$manifest" | while IFS="$(printf '\t')" read -r path size sha; do
    test "$(stat -c %s "$model/$path")" = "$size"
    printf '%s  %s\n' "$sha" "$model/$path" | sha256sum -c -
done > "$run/model-manifest-check.log"

{
    printf 'job_id=%s\nnode=%s\nslurm_node=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$SLURMD_NODENAME"
    printf 'python=%s\n' "$python"
    "$python" -V
    "$python" -m pip show ms_swift jittor jittor-compat pytest
    printf 'repository_commit=%s\n' "$repo_commit"
    printf 'swift_source_commit='; git -C "$state/sources/swift-git-ff512877" rev-parse HEAD
    printf 'core_commit=%s\n' "$core_commit"
    printf 'compat_commit=%s\n' "$compat_commit"
    printf 'core_direct_url='; cat "$state/envs/formal-candidate/lib/python3.11/site-packages/jittor-2.0.2.dist-info/direct_url.json"
    printf 'compat_direct_url='; cat "$state/envs/formal-candidate/lib/python3.11/site-packages/jittor_compat-2.0.2.dist-info/direct_url.json"
    printf 'model_revision=%s\nmodel_path=%s\n' "$CUDA18_MODEL_REVISION" "$model"
    printf 'jittor_home=%s\ncache_root=%s\n' "$jittor_home" "$actual_cache_root"
    printf 'nvcc_path=%s\n' "$JT_BUILD_NVCC_PATH"
    printf 'sentencepiece_overlay=%s\n' "$sentencepiece_overlay"
    printf 'sentencepiece_version='
    "$python" -c 'import sentencepiece; print(sentencepiece.__version__)'
    printf 'sentencepiece_overlay_sha256='
    sha256sum "$sentencepiece_overlay/sentencepiece/__init__.py" | cut -d ' ' -f1
    "$JT_BUILD_NVCC_PATH" --version
    printf 'model_total_bytes=%s\n' "$(grep '^total_bytes' "$manifest" | cut -f2)"
    nvidia-smi -L
    sha256sum "$manifest" "$run/model-manifest-check.log" \
        "$repo/tests/test_cuda18_reward_integration.py" \
        "$repo/examples/infer/demo_reward_model.py" \
        "$repo/examples/deploy/reward_model/server.sh" \
        "$repo/examples/deploy/reward_model/client.py"
} > "$run/runtime.txt" 2>&1

printf 'job_id=%s\nnode=%s\ncache_root=%s\nbuild_key=%s\n' \
    "$SLURM_JOB_ID" "$SLURMD_NODENAME" "$actual_cache_root" "$build_key" > "$ready_file"
export CUDA18_JITTOR_WARMED_FILE="$warm_marker"
if [[ -f "$prior_warm_marker" ]]; then
    printf 'warm_cache_proof=%s\n' "$prior_warm_marker" >> "$run/runtime.txt"
else
    deadline=$((SECONDS + 180))
    while [[ ! -e "$permission_file" ]]; do
        if (( SECONDS >= deadline )); then
            printf 'JIT_PERMIT_TIMEOUT\n' > "$run/job-exit-reason.txt"
            exit 88
        fi
        sleep 1
    done
    printf 'cold_jit_permission_granted=%s\n' "$(date -Is)" >> "$run/runtime.txt"
fi

cd "$repo"
set +e
"$python" -m pytest -q -s --basetemp="$run/pytest-tmp" --junitxml="$run/junit.xml" \
    tests/test_cuda18_reward_integration.py::test_reward_inference_example_matches_native_cuda_reference \
    tests/test_cuda18_reward_integration.py::test_reward_http_service_matches_direct_cuda_score \
    > "$run/live-reward-pytest.log" 2>&1
pytest_rc=$?
set -e
printf '%s\n' "$pytest_rc" > "$run/pytest-exit-code.txt"
cat "$run/live-reward-pytest.log"
sha256sum "$run/runtime.txt" "$run/model-manifest-check.log" \
    "$run/live-reward-pytest.log" "$run/junit.xml" "$run/pytest-exit-code.txt" \
    > "$run/evidence-sha256.txt"
exit "$pytest_rc"
