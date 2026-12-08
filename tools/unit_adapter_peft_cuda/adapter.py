"""Run the pinned official Swift adapter-forward node with an explicit CUDA placement fixture.

The upstream test source is copied unchanged by the frozen official runner. This
fixture changes model/input device placement and records assertion operands.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from run_upstream_tests import ROOT, SNAPSHOT, selection, execute

NODE = 'tests/tuners/test_swift_base.py::TestSwift::test_swift_adapter_forward'

class CudaPlacement:
    def __init__(self):
        self.trace = Path(os.environ['C_GPU_PLACEMENT_TRACE'])

    def emit(self, kind, **data):
        with self.trace.open('a') as f:
            f.write(json.dumps(dict(kind=kind, **data), sort_keys=True) + '\n')

    def pytest_runtest_call(self, item):
        # hookwrapper via the decorated implementation below
        pass


def fixture_hook(plugin):
    import pytest
    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(item):
        if item.nodeid != NODE:
            yield
            return
        import torch
        module = item.module
        original_model = module.Model
        original_preprocessor = module.Preprocessor
        original_allclose = torch.allclose
        original_prepare = module.Swift.prepare_model
        class ModelOnCuda:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                model = original_model.from_pretrained(*args, **kwargs)
                model = model.to('cuda')
                devices = sorted({str(p.device) for p in model.parameters()})
                plugin.emit('model_after_placement', requested_id=args[0], parameter_devices=devices)
                assert devices and all(d.startswith('cuda') for d in devices), devices
                return model
        class PreprocessorOnCuda:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                pre = original_preprocessor.from_pretrained(*args, **kwargs)
                class Bound:
                    def __call__(self, *a, **kw):
                        result = pre(*a, **kw)
                        moved = {k: v.to('cuda') if hasattr(v, 'to') else v for k, v in result.items()}
                        plugin.emit('input_after_placement', devices={k: str(v.device) for k, v in moved.items() if hasattr(v, 'device')})
                        assert all(str(v.device).startswith('cuda') for v in moved.values() if hasattr(v, 'device'))
                        return moved
                return Bound()
        def prepare_on_cuda(*args, **kwargs):
            prepared = original_prepare(*args, **kwargs)
            # Swift adds adapter tensors after the base model has moved to CUDA.
            # Keep the original adapter construction, then place the complete result.
            prepared = prepared.to('cuda')
            devices = {str(p.device) for p in prepared.parameters()}
            plugin.emit('prepared_model_after_placement', parameter_devices=sorted(devices),
                        parameter_count=sum(p.numel() for p in prepared.parameters()))
            assert devices and all(d.startswith('cuda') for d in devices), devices
            return prepared
        def allclose_traced(a, b, *args, **kwargs):
            ad, bd = str(a.device), str(b.device)
            plugin.emit('original_assertion_allclose', left_device=ad, right_device=bd, left_shape=list(a.shape), right_shape=list(b.shape))
            assert ad.startswith('cuda') and bd.startswith('cuda'), (ad, bd)
            return original_allclose(a, b, *args, **kwargs)
        module.Model = ModelOnCuda
        module.Preprocessor = PreprocessorOnCuda
        module.Swift.prepare_model = staticmethod(prepare_on_cuda)
        torch.allclose = allclose_traced
        plugin.emit('fixture', device_change='explicit model and preprocessor output placement on cuda', original_test_file_unchanged=True)
        try:
            yield
        finally:
            module.Model = original_model
            module.Preprocessor = original_preprocessor
            module.Swift.prepare_model = staticmethod(original_prepare)
            torch.allclose = original_allclose
    return pytest_runtest_call


def worker(backend, device, output, node):
    import pytest
    plugin = CudaPlacement()
    plugin.pytest_runtest_call = fixture_hook(plugin)
    real_main = pytest.main
    def augmented(args, plugins=None):
        return real_main(args, plugins=(plugins or []) + [plugin])
    pytest.main = augmented
    try:
        return execute(backend, device, output, [node])
    finally:
        pytest.main = real_main


def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--backend', choices=['jittor','torch'], required=True)
    p.add_argument('--device', choices=['cuda'], required=True)
    p.add_argument('--node', required=True)
    p.add_argument('--output', required=True)
    a=p.parse_args()
    assert a.node == NODE
    selection(None, [a.node])
    assert not Path(a.output).exists()
    with tempfile.TemporaryDirectory(prefix='swift-official-gpu-') as directory:
        work=Path(directory)
        shutil.copytree(SNAPSHOT/'tests',work/'tests')
        shutil.copy2(ROOT/'upstream/runner.ini',work/'pytest.ini')
        env=os.environ.copy()
        env.pop('PYTEST_ADDOPTS',None)
        env.pop('PYTEST_PLUGINS',None)
        env.update(PYTHONDONTWRITEBYTECODE='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MODELSCOPE_OFFLINE='1')
        env['PYTHONPATH']=os.pathsep.join(filter(None,[str(Path(__file__).resolve().parent),env.get('PYTHONPATH'),str(ROOT/'tools'),str(work)]))
        command=[sys.executable,'-u','-c','from run_gpu_fixture import worker; import sys; raise SystemExit(worker(*sys.argv[1:]))',a.backend,a.device,str(Path(a.output).resolve()),a.node]
        return subprocess.run(command,env=env,cwd=work,check=False).returncode

if __name__=='__main__':
    raise SystemExit(main())
