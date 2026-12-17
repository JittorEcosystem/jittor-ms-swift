"""Run the four pinned top-k originals with a recorded CUDA device argument.

Only the helper's device argument changes. Test inputs and assertions are kept.
Framework imports happen inside the compute worker, never during preparation.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from run_upstream_tests import ROOT, SNAPSHOT, execute, selection

FILE = 'tests/utils/test_assemble_teacher_topk_logprobs.py'
NODES = [FILE + '::' + name for name in (
    'TestPacked::test_single_sample', 'TestPacked::test_two_samples',
    'TestNonPacked::test_no_offset', 'TestNonPacked::test_with_offsets')]


class Placement:
    def emit(self, **record):
        with Path(os.environ['C_GPU_PLACEMENT_TRACE']).open('a') as stream:
            stream.write(json.dumps(record, sort_keys=True) + '\n')


def make_hook(plugin):
    import pytest

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(item):
        if item.nodeid not in NODES:
            yield
            return
        import torch
        module = item.module
        original = module.assemble_teacher_topk_logprobs

        def on_cuda(*args, **kwargs):
            requested = str(kwargs['device'])
            assert requested == 'cpu', requested
            kwargs = dict(kwargs, device=torch.device('cuda:0'))
            outputs = original(*args, **kwargs)
            tensors = []
            for tensor in outputs:
                device = str(tensor.device)
                assert device.startswith('cuda'), device
                # JSON nulls encode nonfinite positions; exact masks are separate.
                import math
                values = tensor.detach().cpu().tolist()

                def encode(value):
                    if isinstance(value, list):
                        return [encode(v) for v in value]
                    return value if math.isfinite(value) else None

                def mask(value, predicate):
                    if isinstance(value, list):
                        return [mask(v, predicate) for v in value]
                    return predicate(value)

                tensors.append(dict(device=device, shape=list(tensor.shape),
                                    dtype=str(tensor.dtype), values=encode(values),
                                    finite=mask(values, math.isfinite),
                                    posinf=mask(values, lambda v: v == float('inf')),
                                    neginf=mask(values, lambda v: v == -float('inf'))))
            plugin.emit(node_id=item.nodeid, kind='helper_output',
                        original_device=requested, configured_device='cuda:0',
                        tensors=tensors)
            return outputs

        module.assemble_teacher_topk_logprobs = on_cuda
        try:
            yield
        finally:
            module.assemble_teacher_topk_logprobs = original

    return pytest_runtest_call


def worker(backend, output):
    import pytest
    plugin = Placement()
    plugin.pytest_runtest_call = make_hook(plugin)
    original = pytest.main

    def augmented(args, plugins=None):
        return original(args, plugins=(plugins or []) + [plugin])

    pytest.main = augmented
    try:
        return execute(backend, 'cuda', output, NODES)
    finally:
        pytest.main = original


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=['torch', 'jittor'], required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    selection(None, NODES)
    output = str(Path(args.output).resolve())
    assert not Path(output).exists()
    with tempfile.TemporaryDirectory(prefix='swift-topk4-gpu-') as directory:
        work = Path(directory)
        shutil.copytree(SNAPSHOT / 'tests', work / 'tests')
        shutil.copy2(ROOT / 'upstream/runner.ini', work / 'pytest.ini')
        env = os.environ.copy()
        env.pop('PYTEST_ADDOPTS', None)
        env.pop('PYTEST_PLUGINS', None)
        env.update(PYTHONDONTWRITEBYTECODE='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', MODELSCOPE_OFFLINE='1')
        env['PYTHONPATH'] = os.pathsep.join(filter(None, [
            str(Path(__file__).resolve().parent), env.get('PYTHONPATH'),
            str(ROOT / 'tools'), str(work)]))
        return subprocess.run([
            sys.executable, '-u', '-c',
            'from run_gpu_fixture import worker; import sys; raise SystemExit(worker(*sys.argv[1:]))',
            args.backend, output], cwd=work, env=env, check=False).returncode


if __name__ == '__main__':
    raise SystemExit(main())
