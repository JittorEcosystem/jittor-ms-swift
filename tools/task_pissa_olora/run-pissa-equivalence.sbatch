#!/usr/bin/env bash
#SBATCH --job-name=msw-c29-pissa-eq
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-29/runs/slurm-%j.out
set -euo pipefail

TASK=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-29
DOWNSTREAM="$TASK/source/downstream"
PY="$TASK/venv/bin/python"
CACHE="$TASK/cache/jittor-507742d-sm89"
CORE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-21/core-vcs-source-507-depth1
MODEL=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
OUTPUT_ROOT="$TASK/runs/acceptance-154818/pissa"
RUN="$TASK/runs/pissa-conversion-equivalence-$SLURM_JOB_ID"
DIAG="$RUN/diagnosis.json"
mkdir -p "$RUN" "$TASK/home" "$TASK/cache/xdg" "$TASK/cache/ccache"

export C29_DOWNSTREAM="$DOWNSTREAM" C29_MODEL="$MODEL" C29_OUTPUT_ROOT="$OUTPUT_ROOT"
export C29_CORE_SOURCE_PATH="$CORE" C29_DIAG_OUTPUT="$DIAG"
export HOME="$TASK/home" TMPDIR="${SLURM_TMPDIR:-/tmp}/c29-pissa-eq-$SLURM_JOB_ID"
export XDG_CACHE_HOME="$TASK/cache/xdg" JITTOR_HOME="$CACHE" CCACHE_DIR="$TASK/cache/ccache" CCACHE_NOHASHDIR=1
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1
CUDA_HOME=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux
export CUDA_HOME nvcc_path="$CUDA_HOME/bin/nvcc" JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc" PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export JITTOR_TORCH_SHIM=1 backend_fallback=error use_cuda=1 use_parallel_op_compiler=0 DISABLE_MULTIPROCESSING=1 MS_SWIFT_DELIVERY_RUNTIME=jittor
mkdir -p "$TMPDIR"
cd "$DOWNSTREAM"

set +e
"$PY" -m pytest -vv -ra --junitxml="$RUN/junit.xml" tests/integration/test_cuda29_pissa_conversion_equivalence.py > "$RUN/pytest.log" 2>&1
PYTEST_EXIT=$?
set -e

"$PY" - "$RUN" "$PYTEST_EXIT" <<'PY'
import hashlib, json, pathlib, subprocess, sys
run, exit_code = pathlib.Path(sys.argv[1]), int(sys.argv[2])
repo = pathlib.Path.cwd()
test_path = pathlib.Path('tests/integration/test_cuda29_pissa_conversion_equivalence.py')
diagnostic_path = pathlib.Path('tools/task_pissa_olora/diagnose_pissa_reload.py')
report_path = run / 'diagnosis.json'
report = json.loads(report_path.read_text()) if report_path.is_file() else {}
def sha(path):
    path = pathlib.Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
compat = json.loads((repo / 'compatibility.json').read_text())
receipt = {
    'task': 'CUDA-29', 'algorithm': 'pissa', 'job_id': __import__('os').environ.get('SLURM_JOB_ID'),
    'status': 'passed' if exit_code == 0 else 'failed', 'pytest_exit_code': exit_code,
    'pytest_command': [sys.executable, '-m', 'pytest', '-vv', '-ra', f'--junitxml={run / "junit.xml"}', str(test_path)],
    'pytest_log_path': str(run / 'pytest.log'), 'pytest_log_sha256': sha(run / 'pytest.log'),
    'junit_path': str(run / 'junit.xml'), 'junit_sha256': sha(run / 'junit.xml'),
    'downstream_commit': subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
    'core_commit': compat['framework_source_commit'], 'swift_commit': compat['upstream_commit'],
    'test_path': str(test_path), 'test_sha256': sha(repo / test_path),
    'diagnostic_script_path': str(diagnostic_path), 'diagnostic_script_sha256': sha(repo / diagnostic_path),
    'pytest_subprocess_log_path': str(report_path.with_suffix('.pytest-subprocess.log')),
    'pytest_subprocess_log_sha256': sha(report_path.with_suffix('.pytest-subprocess.log')),
    'diagnosis_path': str(report_path), 'diagnosis_sha256': sha(report_path),
    'nodeid': 'tests/integration/test_cuda29_pissa_conversion_equivalence.py::test_pissa_converted_adapter_fp32_equivalence',
    'device': report.get('gpu'), 'backend': report.get('backend'), 'fallback_count': report.get('backend_fallback_count'),
    'reference_logits_sha256': report.get('same_process_reference_logits_sha256'),
    'probe_inputs_sha256': report.get('probe_inputs_sha256'),
    'converted_adapter_sha256': report.get('adapter_factor_diagnostics',{}).get('adapter_files',{}).get('converted',{}).get('sha256'),
    'legacy_max_abs_logit_error': report.get('fresh_load_vs_same_process',{}).get('max_abs'),
    'effective_delta_max_abs_fp32': report.get('adapter_factor_diagnostics',{}).get('max_abs',{}).get('effective_delta_error_fp32'),
    'logits_relative_rms': report.get('fresh_load_vs_same_process',{}).get('relative_rms'),
    'logits_p99_abs': report.get('fresh_load_vs_same_process',{}).get('p99_abs'),
    'gate_thresholds': {'effective_delta_max_abs_fp32': 1e-6, 'logits_relative_rms': 1e-5, 'logits_p99_abs': 1e-4},
    'legacy_max_abs_gate_atol': 1e-4,
    'legacy_gate_verdict': 'failed' if report.get('fresh_load_vs_same_process',{}).get('max_abs',0) > 1e-4 else 'passed',
    'backend_fallback_count': report.get('backend_fallback_count'),
}
(run / 'pytest-execution.json').write_text(json.dumps(receipt, indent=2) + '\n')
(run / 'SHA256SUMS').write_text('\n'.join(f'{sha(run / n)}  {n}' for n in ('pytest.log','junit.xml','pytest-execution.json','diagnosis.json','diagnosis.pytest-subprocess.log') if (run / n).is_file()) + '\n')
print(json.dumps(receipt, indent=2))
PY
exit "$PYTEST_EXIT"
