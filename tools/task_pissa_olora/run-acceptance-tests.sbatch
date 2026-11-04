#!/usr/bin/env bash
#SBATCH --job-name=msw-c29-tests
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-29/runs/slurm-%j.out
set -euo pipefail
TASK=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-29
DOWNSTREAM="$TASK/source/downstream"
MODEL=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
DATA=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261004-qwen2-sft-v5/train.jsonl
PY="$TASK/venv/bin/python"
CACHE="$TASK/cache/jittor-507742d-sm89"
TEST_ROOT="$TASK/runs/acceptance-$SLURM_JOB_ID"
test "$(sha256sum "$MODEL/model.safetensors" | cut -d' ' -f1)" = 9cd8fc8c85a197b8c551d6b931b5709fe2611889d6b44945876472fecdf77cad
test "$(sha256sum "$DATA" | cut -d' ' -f1)" = f38c72953cf933f85bf12abd50d56ed5d7fe1ec13d4a5952c1d2296fec5a65af
export C29_TEST_RUN_ROOT="$TEST_ROOT" C29_TASK_ROOT="$TASK/runs"
export C29_MODEL="$MODEL" C29_DATA="$DATA" C29_PYTHON="$PY" C29_CACHE="$CACHE"
export C29_CORE_SOURCE_PATH=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-21/core-vcs-source-507-depth1
export C29_SWIFT_SOURCE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/sources/swift-git-ff512877
export C29_CUPY_WHEEL_ROOT="$TASK/dependencies/cupy-cuda12x-13.6.0"
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1
export HOME="$TASK/home" TMPDIR="${SLURM_TMPDIR:-/tmp}/c29-tests-$SLURM_JOB_ID" XDG_CACHE_HOME="$TASK/cache/xdg"
CUDA_HOME=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux
export JITTOR_HOME="$CACHE" CCACHE_DIR="$TASK/cache/ccache" CCACHE_NOHASHDIR=1
export CUDA_HOME nvcc_path="$CUDA_HOME/bin/nvcc" JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc" PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export JITTOR_TORCH_SHIM=1 backend_fallback=error use_cuda=1 use_parallel_op_compiler=0 DISABLE_MULTIPROCESSING=1 MS_SWIFT_DELIVERY_RUNTIME=jittor
mkdir -p "$TEST_ROOT" "$HOME" "$XDG_CACHE_HOME" "$CCACHE_DIR" "$TMPDIR"
cd "$DOWNSTREAM"
set +e
"$PY" -m pytest -vv -ra --junitxml="$TEST_ROOT/junit.xml" tests/integration/test_cuda29_public_pissa_olora.py > "$TEST_ROOT/pytest.log" 2>&1
PYTEST_EXIT=$?
set -e
"$PY" - "$TEST_ROOT" "$PYTEST_EXIT" <<'PY'
import hashlib, json, pathlib, subprocess, sys
root, exit_code = pathlib.Path(sys.argv[1]), int(sys.argv[2])
repo = pathlib.Path.cwd()
test_file = repo / 'tests/integration/test_cuda29_public_pissa_olora.py'
compatibility = json.loads((repo / 'compatibility.json').read_text())
receipt = {
    'downstream_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
    'core_commit': compatibility['framework_source_commit'],
    'swift_commit': compatibility['upstream_commit'],
    'test_file': str(test_file),
    'test_file_sha256': hashlib.sha256(test_file.read_bytes()).hexdigest(),
    'pytest_command': [sys.executable, '-m', 'pytest', '-vv', '-ra', f'--junitxml={root / "junit.xml"}', 'tests/integration/test_cuda29_public_pissa_olora.py'],
    'exit_code': exit_code,
    'pytest_log_sha256': hashlib.sha256((root / 'pytest.log').read_bytes()).hexdigest(),
    'junit_sha256': hashlib.sha256((root / 'junit.xml').read_bytes()).hexdigest() if (root / 'junit.xml').is_file() else None,
    'status': 'passed' if exit_code == 0 else 'failed',
}
(root / 'pytest-execution.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
PY
exit "$PYTEST_EXIT"
