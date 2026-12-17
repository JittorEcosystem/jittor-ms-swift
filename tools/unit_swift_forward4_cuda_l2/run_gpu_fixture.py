"""Pinned Swift forward originals with explicit CUDA model/input/adapter placement."""
import argparse
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from run_upstream_tests import ROOT, SNAPSHOT, execute, selection

FILE = 'tests/tuners/test_swift_base.py'
NODES = {FILE + '::TestSwift::' + name for name in (
    'test_swift_lora_forward', 'test_swift_prompt_forward',
    'test_swift_restuner_forward', 'test_swift_side_bert')}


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
        model_factory, preprocessor_factory = module.Model, module.Preprocessor
        prepare, reload_model = module.Swift.prepare_model, module.Swift.from_pretrained
        allclose, isclose = torch.allclose, torch.isclose
        original_file = Path(module.__file__).resolve()

        def place(model, stage):
            before = sorted({str(parameter.device) for parameter in model.parameters()})
            model = model.to('cuda:0')
            after = sorted({str(parameter.device) for parameter in model.parameters()})
            plugin.emit(stage, node_id=item.nodeid, devices_before=before, parameter_devices=after)
            assert after and all(device == 'cuda:0' for device in after), after
            if stage == 'prepared_model':
                from safetensors.torch import load_file, save_file
                import hashlib
                shared = Path(os.environ['C_GPU_SHARED_INITIALIZATION_DIR'])
                mode = os.environ['C_GPU_SHARED_INITIALIZATION_MODE']
                filename = shared / (item.name + '.safetensors')
                trainable = {name: parameter for name, parameter in model.named_parameters()
                             if parameter.requires_grad}
                assert trainable, 'No trainable adapter parameters were found'
                if mode == 'capture':
                    shared.mkdir(parents=True, exist_ok=True)
                    assert not filename.exists(), filename
                    save_file({name: parameter.detach().cpu().contiguous().clone()
                               for name, parameter in trainable.items()}, str(filename))
                elif mode == 'replay':
                    tensors = load_file(str(filename))
                    assert set(tensors) == set(trainable), (sorted(tensors), sorted(trainable))
                    with torch.no_grad():
                        for name, parameter in trainable.items():
                            source = tensors[name]
                            assert list(source.shape) == list(parameter.shape), name
                            assert source.dtype == parameter.dtype, (name, source.dtype, parameter.dtype)
                            parameter.copy_(source.to('cuda:0'))
                else:
                    raise AssertionError(mode)
                plugin.emit('shared_initialization', node_id=item.nodeid, mode=mode,
                            parameter_count=len(trainable), names=sorted(trainable),
                            artifact_sha256=hashlib.sha256(filename.read_bytes()).hexdigest(),
                            algorithm_and_original_assertions_unchanged=True)
            return model

        class ModelOnCuda:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                return place(model_factory.from_pretrained(*args, **kwargs), 'loaded_model')

        class PreprocessorOnCuda:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                processor = preprocessor_factory.from_pretrained(*args, **kwargs)

                class Bound:
                    def __call__(self, *args, **kwargs):
                        output = processor(*args, **kwargs)
                        output = {key: value.to('cuda:0') if hasattr(value, 'to') else value
                                  for key, value in output.items()}
                        devices = {key: str(value.device) for key, value in output.items()
                                   if hasattr(value, 'device')}
                        assert devices and all(value == 'cuda:0' for value in devices.values()), devices
                        plugin.emit('input', node_id=item.nodeid, devices=devices)
                        return output

                return Bound()

        def prepared(*args, **kwargs):
            return place(prepare(*args, **kwargs), 'prepared_model')

        def reloaded(*args, **kwargs):
            return place(reload_model(*args, **kwargs), 'reloaded_model')

        def record_comparison(kind, original, a, b, args, kwargs, caller):
            if Path(caller.f_code.co_filename).resolve() != original_file:
                return original(a, b, *args, **kwargs)
            devices = [str(a.device), str(b.device)]
            assert devices == ['cuda:0', 'cuda:0'], devices
            result = original(a, b, *args, **kwargs)
            data = dict(node_id=item.nodeid, line=caller.f_lineno, devices=devices,
                        left_shape=list(a.shape), right_shape=list(b.shape),
                        left_dtype=str(a.dtype), right_dtype=str(b.dtype))
            if kind == 'allclose':
                data['result'] = bool(result)
                # Only small embedding operands, never whole checkpoint tensors.
                if a.numel() <= 65536 and b.numel() <= 65536:
                    data.update(left=a.detach().cpu().tolist(), right=b.detach().cpu().tolist())
            plugin.emit(kind, **data)
            return result

        def traced_allclose(a, b, *args, **kwargs):
            return record_comparison('allclose', allclose, a, b, args, kwargs,
                                     inspect.currentframe().f_back)

        def traced_isclose(a, b, *args, **kwargs):
            return record_comparison('isclose', isclose, a, b, args, kwargs,
                                     inspect.currentframe().f_back)

        module.Model, module.Preprocessor = ModelOnCuda, PreprocessorOnCuda
        module.Swift.prepare_model = staticmethod(prepared)
        module.Swift.from_pretrained = staticmethod(reloaded)
        torch.allclose, torch.isclose = traced_allclose, traced_isclose
        plugin.emit('fixture', node_id=item.nodeid,
                    device_change='model/input/injected and restored adapters on cuda:0',
                    original_test_source_unchanged=True)
        try:
            yield
        finally:
            module.Model, module.Preprocessor = model_factory, preprocessor_factory
            module.Swift.prepare_model = staticmethod(prepare)
            module.Swift.from_pretrained = staticmethod(reload_model)
            torch.allclose, torch.isclose = allclose, isclose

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
    with tempfile.TemporaryDirectory(prefix='swift-forward4-gpu-') as directory:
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
            'from run_gpu_fixture import worker; import sys; raise SystemExit(worker(*sys.argv[1:]))',
            args.backend, output, args.node], cwd=work, env=env, check=False).returncode


if __name__ == '__main__':
    raise SystemExit(main())
