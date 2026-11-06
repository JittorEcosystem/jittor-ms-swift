#!/usr/bin/env bash
#SBATCH --job-name=rerank-listwise
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/RERANKER-LISTWISE/logs/slurm-%j.out
set -euo pipefail

state=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/RERANKER-LISTWISE
source_dir="$state/source"
python=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/envs/formal-candidate/bin/python
model=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
run_dir="$state/output/$SLURM_JOB_ID"

unset JITTOR_COMPAT_SOURCE JITTOR_TORCH_INDEPENDENT JITTOR_TORCH_PROJECT_ROOT
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_DEACTIVATE_ASYNC_LOAD=1 JITTOR_ECOSYSTEM_TF32=0 JITTOR_TORCH_SHIM=1
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MAX_JOBS=4
export JITTOR_HOME="${RERANKER_JITTOR_HOME:-$state/cache/jittor-$SLURM_JOB_ID}"
export JITTOR_TORCH_CACHE_ROOT="$state/cache/torch-shim"
export XDG_CACHE_HOME="$state/cache/xdg" HF_HOME="$state/cache/hf"
export TMPDIR="$state/tmp/$SLURM_JOB_ID"
export RERANKER_MODEL="$model"
export RERANKER_AUDIT_JSON="$run_dir/candidate-audit.json"
export RERANKER_TEST_FILE="$source_dir/test_qwen2_generative_listwise_cuda.py"
export RERANKER_CORE_COMMIT=fa124604ffbca11ec2236b647d0725621d5b1298
export RERANKER_COMPAT_COMMIT=f82913e38fbf0487e64a898449a75e1021e520c4
export RERANKER_SWIFT_COMMIT=ff5128777dd3dc5538f1a95fbcc29442c327d7d2
export RERANKER_DOWNSTREAM_INSTALLED_COMMIT=f5c8e713d59e63499fdac6d5bab0bb50813a7f00

mkdir -p "$run_dir" "$TMPDIR" "$JITTOR_HOME" "$JITTOR_TORCH_CACHE_ROOT" "$XDG_CACHE_HOME" "$HF_HOME"
: "${RERANKER_REPOSITORY_COMMIT:?pass the exact test-source commit with sbatch --export}"
cd "$source_dir"

{
    echo "NODE=$SLURMD_NODENAME"
    nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
    sha256sum "$model/config.json" "$model/model.safetensors" "$model/tokenizer.json"
    "$python" - <<'PY'
from importlib import metadata as md
for name in ("jittor", "jittor-compat", "jittor-ms-swift", "ms-swift", "transformers", "datasets", "pytest"):
    print("PACKAGE", name, md.version(name))
PY
} > "$run_dir/environment.log" 2>&1

command=("$python" -m pytest -q -ra "$source_dir/test_qwen2_generative_listwise_cuda.py::test_qwen2_generative_listwise_three_steps_preserve_candidate_binding")
printf '%q ' "${command[@]}" > "$run_dir/command.txt"
printf '\n' >> "$run_dir/command.txt"
set +e
"${command[@]}" > "$run_dir/pytest.log" 2>&1
test_exit=$?
set -e

"$python" - "$run_dir/runner-receipt.json" "$SLURM_JOB_ID" "$SLURMD_NODENAME" "$test_exit" <<'PY'
import hashlib,json,os,sys
result_path=os.environ["RERANKER_AUDIT_JSON"]
def sha256(path):
    digest=hashlib.sha256()
    with open(path,"rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
payload={"job_id":sys.argv[2],"node":sys.argv[3],"device":"cuda","test_exit":int(sys.argv[4]),
         "nodeid":"test_qwen2_generative_listwise_three_steps_preserve_candidate_binding",
         "repository_commit":os.environ["RERANKER_REPOSITORY_COMMIT"],
         "test_file_sha256":sha256(os.environ["RERANKER_TEST_FILE"]),
         "core_commit":os.environ["RERANKER_CORE_COMMIT"],
         "compat_commit":os.environ["RERANKER_COMPAT_COMMIT"],
         "swift_commit":os.environ["RERANKER_SWIFT_COMMIT"],
         "downstream_installed_commit":os.environ["RERANKER_DOWNSTREAM_INSTALLED_COMMIT"],
         "audit_json_exists":os.path.isfile(result_path),
         "pytest_log_sha256":sha256(os.path.join(os.path.dirname(result_path),"pytest.log")),
         "environment_log_sha256":sha256(os.path.join(os.path.dirname(result_path),"environment.log"))}
json.dump(payload,open(sys.argv[1],"w"),indent=2)
PY
exit "$test_exit"
