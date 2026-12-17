"""Fixed original ViT ResTuning test with explicit CUDA model/input fixture."""
import inspect
import json
import os
from pathlib import Path
import sys
import argparse, shutil, subprocess, tempfile
from run_upstream_tests import ROOT, SNAPSHOT, execute, selection

NODE = 'tests/tuners/test_swift_restuning.py::TestSwiftResTuning::test_swift_restuning_vit'
NODES = {NODE}

def emit(kind, **values):
    with Path(os.environ['C_GPU_PLACEMENT_TRACE']).open('a') as stream:
        stream.write(json.dumps(dict(kind=kind, **values), sort_keys=True) + '\n')

class Placement:
    def pytest_runtest_call(self, item):
        yield

def hook():
    import pytest
    @pytest.hookimpl(hookwrapper=True)
    def call(item):
        if item.nodeid != NODE:
            yield
            return
        import torch
        from transformers import AutoModelForImageClassification
        factory = AutoModelForImageClassification.from_pretrained
        module = item.module
        prepare, reload = module.Swift.prepare_model, module.Swift.from_pretrained
        isclose = torch.isclose
        original_file = Path(module.__file__).resolve()
        def place(model, stage):
            model = model.to('cuda:0')
            devices = sorted({str(p.device) for p in model.parameters()})
            assert devices and all(d == 'cuda:0' for d in devices), devices
            emit(stage, parameter_devices=devices)
            return model
        def input_cuda(model, args):
            values = tuple(a.to('cuda:0') if hasattr(a, 'to') else a for a in args)
            devices = [str(a.device) for a in values if hasattr(a, 'device')]
            assert devices and all(d == 'cuda:0' for d in devices), devices
            emit('forward_input', devices=devices)
            return values
        def loaded(*args, **kwargs):
            model = place(factory(*args, **kwargs), 'loaded_model')
            model.register_forward_pre_hook(input_cuda)
            return model
        def prepared(*args, **kwargs):
            return place(prepare(*args, **kwargs), 'prepared_model')
        def reloaded(*args, **kwargs):
            return place(reload(*args, **kwargs), 'reloaded_model')
        def traced(a, b, *args, **kwargs):
            caller = inspect.currentframe().f_back
            if Path(caller.f_code.co_filename).resolve() != original_file:
                return isclose(a, b, *args, **kwargs)
            devices = [str(a.device), str(b.device)]
            assert devices == ['cuda:0', 'cuda:0'], devices
            result = isclose(a, b, *args, **kwargs)
            data = dict(line=caller.f_lineno, devices=devices, left_shape=list(a.shape),
                        right_shape=list(b.shape), left_dtype=str(a.dtype), right_dtype=str(b.dtype))
            if a.numel() <= 65536 and b.numel() <= 65536:
                data.update(left=a.detach().cpu().tolist(), right=b.detach().cpu().tolist(),
                            result=result.detach().cpu().tolist())
            emit('isclose', **data)
            return result
        AutoModelForImageClassification.from_pretrained = staticmethod(loaded)
        module.Swift.prepare_model = staticmethod(prepared)
        module.Swift.from_pretrained = staticmethod(reloaded)
        torch.isclose = traced
        emit('fixture', original_source_unchanged=True,
             device_change='model, original forward arguments, injected/reloaded adapters to cuda:0')
        try:
            yield
        finally:
            AutoModelForImageClassification.from_pretrained = factory
            module.Swift.prepare_model = staticmethod(prepare)
            module.Swift.from_pretrained = staticmethod(reload)
            torch.isclose = isclose
    return call

def worker(backend, output, node):
    import pytest
    plugin = Placement()
    plugin.pytest_runtest_call = hook()
    original = pytest.main
    pytest.main = lambda args, plugins=None: original(args, plugins=(plugins or [])+[plugin])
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
    with tempfile.TemporaryDirectory(prefix='swift-vit-gpu-') as directory:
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
