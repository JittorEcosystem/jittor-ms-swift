"""Run the two pinned extra-state originals with explicit CUDA tensor placement."""

import argparse
import inspect
import numpy as np
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from run_upstream_tests import ROOT, SNAPSHOT, execute, selection


FILE = 'tests/tuners/test_extra_state_dict.py'
NODES = {FILE + '::TestExtraStateDict::' + name for name in (
    'test_swift_extra_state_dict', 'test_swift_modules_to_save')}


class Placement:
    def emit(self, kind, **record):
        with Path(os.environ['C_GPU_PLACEMENT_TRACE']).open('a') as stream:
            stream.write(json.dumps(dict(kind=kind, **record), sort_keys=True) + '\n')


def make_hook(plugin):
    import pytest

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(item):
        if item.nodeid not in NODES:
            yield
            return
        import torch

        module = item.module
        model_factory = module.Model
        prepare = module.Swift.prepare_model
        reload_model = module.Swift.from_pretrained
        load_file, save_file = module.safe_load_file, module.safe_save_file
        allclose = torch.allclose
        original_file = Path(module.__file__).resolve()

        def place(model, stage):
            before = sorted({str(value.device) for value in model.parameters()})
            model = model.to('cuda:0')
            after = sorted({str(value.device) for value in model.parameters()})
            assert after == ['cuda:0'], after
            plugin.emit(stage, node_id=item.nodeid, devices_before=before,
                        parameter_devices=after)
            return model

        class ModelOnCuda:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                return place(model_factory.from_pretrained(*args, **kwargs), 'loaded_model')

        def prepared(*args, **kwargs):
            return place(prepare(*args, **kwargs), 'prepared_model')

        def reloaded(*args, **kwargs):
            return place(reload_model(*args, **kwargs), 'reloaded_model')

        def cuda_load(*args, **kwargs):
            tensors = load_file(*args, **kwargs)
            before = sorted({str(value.device) for value in tensors.values()})
            tensors = {key: value.to('cuda:0') for key, value in tensors.items()}
            after = sorted({str(value.device) for value in tensors.values()})
            assert tensors and after == ['cuda:0'], after
            plugin.emit('safetensors_load', node_id=item.nodeid,
                        devices_before=before, tensor_devices=after,
                        keys=sorted(tensors))
            return tensors

        def cpu_save(tensors, *args, **kwargs):
            before = sorted({str(value.device) for value in tensors.values()})
            file_tensors = {key: value.detach().cpu().contiguous()
                            for key, value in tensors.items()}
            after = sorted({str(value.device) for value in file_tensors.values()})
            assert after == ['cpu'], after
            plugin.emit('safetensors_save', node_id=item.nodeid,
                        in_memory_devices=before, file_tensor_devices=after,
                        keys=sorted(file_tensors))
            return save_file(file_tensors, *args, **kwargs)

        def traced_allclose(a, b, *args, **kwargs):
            caller = inspect.currentframe().f_back
            if Path(caller.f_code.co_filename).resolve() != original_file:
                return allclose(a, b, *args, **kwargs)
            devices = [str(a.device), str(b.device)]
            assert devices == ['cuda:0', 'cuda:0'], devices
            result = allclose(a, b, *args, **kwargs)
            capture = Path(os.environ['C_GPU_PLACEMENT_TRACE']).parent / (item.nodeid.split('::')[-1] + '-classifier-operands.npz')
            np.savez_compressed(capture, left=a.detach().clone().cpu().numpy(),
                                right=b.detach().clone().cpu().numpy())
            plugin.emit('original_assertion_allclose', node_id=item.nodeid,
                        line=caller.f_lineno, devices=devices, capture_file=capture.name,
                        left_shape=list(a.shape), right_shape=list(b.shape),
                        left_dtype=str(a.dtype), right_dtype=str(b.dtype),
                        result=bool(result))
            return result

        module.Model = ModelOnCuda
        module.safe_load_file, module.safe_save_file = cuda_load, cpu_save
        module.Swift.prepare_model = staticmethod(prepared)
        module.Swift.from_pretrained = staticmethod(reloaded)
        torch.allclose = traced_allclose
        plugin.emit('fixture', node_id=item.nodeid,
                    device_change='model/injected/restored parameters and loaded assertion tensors on cuda:0; safetensors file I/O on CPU',
                    original_test_source_unchanged=True)
        try:
            yield
        finally:
            module.Model = model_factory
            module.safe_load_file, module.safe_save_file = load_file, save_file
            module.Swift.prepare_model = staticmethod(prepare)
            module.Swift.from_pretrained = staticmethod(reload_model)
            torch.allclose = allclose

    return pytest_runtest_call


def worker(backend, output, node):
    import pytest

    plugin = Placement()
    plugin.pytest_runtest_call = make_hook(plugin)
    original = pytest.main
    pytest.main = lambda args, plugins=None: original(args, plugins=(plugins or []) + [plugin])
    try:
        return execute(backend, 'cuda', output, [node])
    finally:
        pytest.main = original


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=['torch', 'jittor'], required=True)
    parser.add_argument('--node', choices=sorted(NODES), required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    selection(None, [args.node])
    output = str(Path(args.output).resolve())
    assert not Path(output).exists()
    with tempfile.TemporaryDirectory(prefix='extra-state-gpu-') as directory:
        work = Path(directory)
        shutil.copytree(SNAPSHOT / 'tests', work / 'tests')
        shutil.copy2(ROOT / 'upstream/runner.ini', work / 'pytest.ini')
        env = os.environ.copy()
        env.pop('PYTEST_ADDOPTS', None)
        env.pop('PYTEST_PLUGINS', None)
        env.update(PYTHONDONTWRITEBYTECODE='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', MODELSCOPE_OFFLINE='1')
        env['PYTHONPATH'] = os.pathsep.join(filter(None, [str(Path(__file__).resolve().parent),
            env.get('PYTHONPATH'), str(ROOT / 'tools'), str(work)]))
        return subprocess.run([sys.executable, '-u', '-c',
            'from run_extra_state_l2_fixture import worker; import sys; raise SystemExit(worker(*sys.argv[1:]))',
            args.backend, output, args.node], cwd=work, env=env, check=False).returncode


if __name__ == '__main__':
    raise SystemExit(main())
