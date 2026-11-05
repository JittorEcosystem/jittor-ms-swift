"""Task-specific CUDA DoRA checkpoint save and fresh-process reload test."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_dora_cuda_checkpoint_reload():
    required = ('CUDA15_DORA_BASE', 'CUDA15_DORA_CHECKPOINT', 'CUDA15_DORA_OUTPUT')
    if not all(os.environ.get(key) for key in required):
        pytest.skip('DoRA CUDA checkpoint paths are required')
    base = Path(os.environ['CUDA15_DORA_BASE'])
    checkpoint = Path(os.environ['CUDA15_DORA_CHECKPOINT'])
    output = Path(os.environ['CUDA15_DORA_OUTPUT'])
    helper = Path(__file__).resolve().parents[1] / 'examples/train/tuners/dora/test_dora_cuda_checkpoint_reload.py'
    save_record = output.parent / 'pytest-save.json'
    reload_record = output.parent / 'pytest-reload.json'
    assert not output.exists(), f'refusing to overwrite {output}'
    assert json.loads((checkpoint / 'trainer_state.json').read_text())['global_step'] == 8

    common = ['--base', str(base), '--checkpoint', str(checkpoint)]
    save_cmd = [sys.executable, str(helper), 'save', *common,
                '--output', str(output), '--record', str(save_record)]
    save = subprocess.run(save_cmd, text=True, capture_output=True, check=False)
    assert save.returncode == 0, f'save subprocess failed\nstdout:\n{save.stdout}\nstderr:\n{save.stderr}'

    reload_cmd = [sys.executable, str(helper), 'reload', *common, '--load-adapter', str(output),
                  '--output', str(output), '--record', str(reload_record)]
    reload = subprocess.run(reload_cmd, text=True, capture_output=True, check=False)
    assert reload.returncode == 0, (
        f'reload subprocess failed\nstdout:\n{reload.stdout}\nstderr:\n{reload.stderr}')

    saved, loaded = json.loads(save_record.read_text()), json.loads(reload_record.read_text())
    for report, phase in ((saved, 'save'), (loaded, 'reload')):
        assert report['phase'] == phase
        assert report['device'] == 'cuda:0' and report['model_devices'] == ['cuda:0']
        assert report['cuda_device'] == 'NVIDIA GeForce RTX 4090'
        assert report['source_training_job'] == '151460' and report['checkpoint_global_step'] == 8
        assert report['jittor_commit'] == '0a23c2410cf3571e15200466b4caf4019f90d8cf'
        assert report['jittor_compat_commit'] == '0a23c2410cf3571e15200466b4caf4019f90d8cf'
        assert report['ms_swift_version'] == '4.5.2'
        assert report['fallback_before'] == report['fallback_after'] == 0
    assert saved['config']['use_dora'] is True
    assert saved['config']['lora_dropout'] == 0.0
    assert saved['config']['r'] == 8 and saved['config']['lora_alpha'] == 16
    assert saved['checkpoint_adapter_sha256'] == saved['saved_adapter_sha256']
    assert loaded['reloaded_adapter_sha256'] == saved['saved_adapter_sha256']
    assert loaded['max_abs_logit_error'] <= 1e-6
    assert loaded['logits_shape'] == saved['logits_shape']
