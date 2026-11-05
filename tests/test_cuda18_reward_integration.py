"""Live CUDA-18 reward inference and serving acceptance tests.

These tests call the repository examples in child processes with the installed
Swift/Jittor packages. They require an already-present pinned model snapshot;
they never download model or dataset assets.
"""

import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = 'Shanghai_AI_Laboratory/internlm2-1_8b-reward'
MODEL_REVISION = 'eba9b5440705a17171b98e729ffa4596b92f6885'
MESSAGES = [
    {'role': 'user', 'content': "Hello! What's your name?"},
    {'role': 'assistant', 'content': 'My name is InternLM2! A helpful AI assistant. What can I do for you?'},
]
MODEL_PATH = Path(os.environ.get('CUDA18_MODEL_PATH', ''))
MODEL_FILES = {
    'config.json': 813,
    'tokenizer.model': 1_477_754,
    'model-00001-of-00002.safetensors': 1_981_392_544,
    'model-00002-of-00002.safetensors': 1_417_790_344,
}
HAS_PINNED_MODEL = (
    bool(os.environ.get('CUDA18_MODEL_PATH'))
    and os.environ.get('CUDA18_MODEL_REVISION') == MODEL_REVISION
    and all((MODEL_PATH / name).is_file() and (MODEL_PATH / name).stat().st_size == size
            for name, size in MODEL_FILES.items())
)


def _runtime_env(tmp_path, **extra):
    env = os.environ.copy()
    env['PATH'] = str(Path(sys.executable).parent) + os.pathsep + env.get('PATH', '')
    env.update({
        'CUDA_VISIBLE_DEVICES': '0',
        'JITTOR_TORCH_SHIM': '1',
        'PYTHONUNBUFFERED': '1',
        'PYTHONNOUSERSITE': '1',
        'HF_HUB_OFFLINE': '1',
        'TRANSFORMERS_OFFLINE': '1',
        'MODELSCOPE_OFFLINE': '1',
        'HF_DATASETS_OFFLINE': '1',
        'CUDA18_MODEL_PATH': str(MODEL_PATH),
        'HOME': str(tmp_path / 'home'),
        'HF_HOME': str(tmp_path / 'hf'),
        'MODELSCOPE_CACHE': str(tmp_path / 'modelscope'),
        'XDG_CACHE_HOME': str(tmp_path / 'xdg'),
        # Share the task's claimed cache across the direct inference and HTTP
        # server subprocesses; otherwise each temporary test directory forces
        # an independent cold Jittor build.
        'JITTOR_HOME': os.environ.get(
            'CUDA18_JITTOR_HOME', os.environ.get('JITTOR_HOME', str(tmp_path / 'jittor'))),
    })
    env.update(extra)
    for key in ('HOME', 'HF_HOME', 'MODELSCOPE_CACHE', 'XDG_CACHE_HOME', 'JITTOR_HOME'):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    return env


def _run(args, *, env, log_path):
    completed = subprocess.run(args, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log_path.write_text(completed.stdout, encoding='utf-8')
    assert completed.returncode == 0, f'command failed ({completed.returncode}): {args}\n{completed.stdout}'


@pytest.fixture(scope='module')
def actual_scores(tmp_path_factory):
    if not HAS_PINNED_MODEL:
        pytest.skip('pinned CUDA-18 model weights are absent; set CUDA18_MODEL_PATH to the existing snapshot')

    revision = os.environ.get('CUDA18_MODEL_REVISION')
    if revision != MODEL_REVISION:
        pytest.fail(f'unexpected model revision {revision}; required {MODEL_REVISION}')

    root = tmp_path_factory.mktemp('cuda18-real-inference')
    candidate_path = root / 'candidate.json'
    oracle_path = root / 'oracle.json'
    candidate_env = _runtime_env(root / 'candidate')
    oracle_python = os.environ.get(
        'CUDA18_ORACLE_PYTHON',
        '/home/xinshen/_state/jittor-ms-swift-cuda-20261102/envs/oracle/bin/python')
    if not Path(oracle_python).is_file():
        pytest.fail(f'independent native Torch oracle Python is unavailable: {oracle_python}')

    _run([
        sys.executable, '-u', str(ROOT / 'examples/infer/demo_reward_model.py'),
        '--backend', 'jittor', '--smoke', '--model', str(MODEL_PATH), '--output-json', str(candidate_path),
    ], env=candidate_env, log_path=root / 'candidate.log')
    # The coordinator releases the cold-JIT lease as soon as this real first
    # CUDA inference has completed and populated the shared task cache.
    warmed_marker = os.environ.get('CUDA18_JITTOR_WARMED_FILE')
    if warmed_marker:
        Path(warmed_marker).write_text('candidate CUDA inference completed\n', encoding='utf-8')
    oracle_env = _runtime_env(root / 'oracle')
    oracle_env.pop('JITTOR_TORCH_SHIM', None)
    oracle_env.pop('JITTOR_HOME', None)
    _run([
        oracle_python, '-u', str(ROOT / 'examples/infer/demo_reward_model.py'),
        '--backend', 'torch', '--smoke', '--model', str(MODEL_PATH), '--output-json', str(oracle_path),
    ], env=oracle_env, log_path=root / 'oracle.log')

    candidate = json.loads(candidate_path.read_text())
    oracle = json.loads(oracle_path.read_text())
    assert candidate['model'] == oracle['model'] == MODEL_ID
    assert candidate['messages'] == oracle['messages'] == MESSAGES
    assert candidate['parameter_count'] == oracle['parameter_count'] == 1_699_581_952
    assert candidate['parameter_dtypes'] == oracle['parameter_dtypes'] == ['float16']
    assert candidate['all_parameters_on_cuda'] is True
    assert candidate['fallback_before'] == candidate['fallback_after'] == 0
    assert math.isfinite(candidate['score']) and math.isfinite(oracle['score'])
    assert abs(oracle['score'] - candidate['score']) <= 0.005 + 0.005 * abs(oracle['score'])
    return {'candidate': candidate, 'oracle': oracle, 'candidate_env': candidate_env, 'root': root}


@pytest.mark.skipif(not HAS_PINNED_MODEL, reason='pinned CUDA-18 model weights are absent; no model download is performed')
def test_reward_inference_example_matches_native_cuda_reference(actual_scores):
    """The example produces one CUDA scalar within the accepted native-Torch tolerance."""
    assert actual_scores['candidate']['score'] == pytest.approx(0.48905426263809204, abs=0.005, rel=0.005)
    assert actual_scores['oracle']['score'] == pytest.approx(0.489501953125, abs=0.005, rel=0.005)


@pytest.mark.skipif(not HAS_PINNED_MODEL, reason='pinned CUDA-18 model weights are absent; no model download is performed')
def test_reward_http_service_matches_direct_cuda_score(actual_scores, tmp_path):
    """The real Swift HTTP server returns the same finite reward as direct inference."""
    root = tmp_path / 'cuda18-http'
    root.mkdir()
    candidate_score = actual_scores['candidate']['score']
    server_report = root / 'server-runtime.json'
    client_report = root / 'client.json'
    env = _runtime_env(root)
    env['CUDA18_SERVER_RESULT'] = str(server_report)
    server_log_path = root / 'server.log'
    server_log_handle = server_log_path.open('w', encoding='utf-8')
    server = subprocess.Popen(
        ['bash', str(ROOT / 'examples/deploy/reward_model/server.sh')],
        cwd=root,
        env=env,
        text=True,
        stdout=server_log_handle,
        stderr=subprocess.STDOUT,
    )
    server_output = ''
    try:
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            if server.poll() is not None:
                server_log_handle.flush()
                server_output = server_log_path.read_text(encoding='utf-8')
                pytest.fail(f'reward server exited before readiness ({server.returncode}):\n{server_output}')
            try:
                with urllib.request.urlopen('http://127.0.0.1:8000/v1/models', timeout=2) as response:
                    models = json.load(response)
                if models.get('data'):
                    break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                time.sleep(2)
        else:
            pytest.fail('reward HTTP server did not become ready within 240 seconds')

        client_env = _runtime_env(root / 'client')
        client_env['CUDA18_MODEL_PATH'] = str(MODEL_PATH)
        _run([
            sys.executable, '-u', str(ROOT / 'examples/deploy/reward_model/client.py'),
            '--output-json', str(client_report),
        ], env=client_env, log_path=root / 'client.log')
    finally:
        if server.poll() is None:
            server.send_signal(signal.SIGINT)
        try:
            server.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
            server.communicate()
            server_log_handle.flush()
            server_log_handle.close()
            server_output = server_log_path.read_text(encoding='utf-8')
            pytest.fail(f'reward HTTP server did not shut down cleanly:\n{server_output}')
        server_log_handle.flush()
        server_log_handle.close()
        server_output = server_log_path.read_text(encoding='utf-8')

    assert server_report.is_file(), f'server did not write runtime receipt:\n{server_output}'
    server_record = json.loads(server_report.read_text())
    client_record = json.loads(client_report.read_text())
    assert server_record['fallback_before'] == server_record['fallback_after'] == 0
    assert client_record['model'] == MODEL_ID
    assert client_record['choice_count'] == 1
    assert client_record['usage']['total_tokens'] > 0
    assert math.isfinite(client_record['score'])
    assert abs(client_record['score'] - candidate_score) <= 1e-5 + 1e-5 * abs(candidate_score)
