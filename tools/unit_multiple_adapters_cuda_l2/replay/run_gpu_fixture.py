"""Pinned Swift serialization and adapter originals with explicit CUDA model/input/adapter placement."""
import argparse
import hashlib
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
NODES = {FILE + '::TestSwift::test_swift_multiple_adapters'}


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
        sbert_factory = module.SbertForSequenceClassification
        peft_reload, peft_load_adapter = module.PeftModel.from_pretrained, module.PeftModel.load_adapter
        original_file = Path(module.__file__).resolve()
        assert hashlib.sha256(original_file.read_bytes()).hexdigest()=='e20bb41f2a8f9cf56229e4c6d6259a4ab2a4a87c1feb8e2ec6be5c6b01143a86'
        import numpy as np
        captured=False
        comparison_count=0
        mode=os.environ['C_GPU_SHARED_INITIALIZATION_MODE']
        shared=Path(os.environ['C_GPU_SHARED_INITIALIZATION_DIR'])
        def tensor_hash(value):
            array=value.detach().cpu().contiguous().numpy()
            assert np.isfinite(array).all()
            return dict(shape=list(array.shape),dtype=str(value.dtype).removeprefix('torch.'),numpy_dtype=array.dtype.str,numel=int(array.size),sha256=hashlib.sha256(array.tobytes()).hexdigest())
        def align_original_adapter_state(model):
            nonlocal captured
            from safetensors.torch import load_file,save_file
            assert not captured;captured=True
            params=dict(model.state_dict())
            assert len(params)==120 and all('lora_' in n or 'adapter' in n for n in params),sorted(params)
            file=shared/(item.name+'.safetensors')
            if mode=='capture':
                shared.mkdir(parents=True,exist_ok=True);assert not file.exists()
                needed=sum(p.numel()*p.element_size() for p in params.values())
                assert shutil.disk_usage(shared).free>=needed+536870912
                save_file({n:p.detach().cpu().contiguous().clone() for n,p in params.items()},str(file))
            else:
                assert mode=='replay';control=load_file(str(file));assert set(control)==set(params)
                live=dict(model.base_model.named_parameters())
                assert set(params)<=set(live),(set(params)-set(live))
                with torch.no_grad():
                    for name in params:
                        value=live[name]
                        ref=control[name]
                        assert list(value.shape)==list(ref.shape),(name,list(value.shape),list(ref.shape))
                        assert str(value.dtype).removeprefix('torch.')==str(ref.dtype).removeprefix('torch.'),(name,str(value.dtype),str(ref.dtype))
                        value.copy_(ref.to('cuda:0'))
                actual=model.state_dict()
                assert all(tensor_hash(actual[n])==tensor_hash(ref) for n,ref in control.items()),'Live model state did not retain replay values'
            plugin.emit('shared_initialization',mode=mode,tensor_count=len(params),names=sorted(params),artifact_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),scope='all120LoRAandAdapter state tensors compared by original;no base weights in asserted state')


        def place(model, stage):
            before = sorted({str(parameter.device) for parameter in model.parameters()})
            model = model.to('cuda:0')
            after = sorted({str(parameter.device) for parameter in model.parameters()})
            plugin.emit(stage, node_id=item.nodeid, devices_before=before, parameter_devices=after)
            assert after and all(device == 'cuda:0' for device in after), after
            return model

        class ModelOnCuda:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                return place(model_factory.from_pretrained(*args, **kwargs), 'loaded_model')

        class SbertOnCuda:
            def __new__(cls, *args, **kwargs):
                return place(sbert_factory(*args, **kwargs), 'constructed_model')

            @staticmethod
            def from_pretrained(*args, **kwargs):
                return place(sbert_factory.from_pretrained(*args, **kwargs), 'loaded_sbert')

        def peft_reloaded(*args, **kwargs):
            return place(peft_reload(*args, **kwargs), 'peft_reloaded_model')

        def peft_adapter_loaded(model, *args, **kwargs):
            result = peft_load_adapter(model, *args, **kwargs)
            place(model, 'peft_adapter_loaded_model')
            return result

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
            direct=Path(inspect.currentframe().f_back.f_code.co_filename).resolve()==original_file
            model=place(prepare(*args, **kwargs), 'prepared_model')
            if direct:align_original_adapter_state(model)
            return model

        def reloaded(*args, **kwargs):
            return place(reload_model(*args, **kwargs), 'reloaded_model')

        def record_comparison(kind, original, a, b, args, kwargs, caller):
            if Path(caller.f_code.co_filename).resolve() != original_file:
                return original(a, b, *args, **kwargs)
            nonlocal comparison_count
            comparison_count+=1
            devices = [str(a.device), str(b.device)]
            assert devices == ['cuda:0', 'cuda:0'], devices
            result = original(a, b, *args, **kwargs)
            data = dict(node_id=item.nodeid, line=caller.f_lineno, devices=devices,
                        left_shape=list(a.shape), right_shape=list(b.shape),
                        left_dtype=str(a.dtype), right_dtype=str(b.dtype))
            assert kind=='isclose'
            key=caller.f_locals.get('key');assert isinstance(key,str)
            data.update(key=key,index=comparison_count,left=tensor_hash(a),right=tensor_hash(b))
            plugin.emit(kind, **data)
            return result

        def traced_allclose(a, b, *args, **kwargs):
            return record_comparison('allclose', allclose, a, b, args, kwargs,
                                     inspect.currentframe().f_back)

        def traced_isclose(a, b, *args, **kwargs):
            return record_comparison('isclose', isclose, a, b, args, kwargs,
                                     inspect.currentframe().f_back)

        module.Model, module.Preprocessor = ModelOnCuda, PreprocessorOnCuda
        module.SbertForSequenceClassification = SbertOnCuda
        module.PeftModel.from_pretrained = staticmethod(peft_reloaded)
        module.PeftModel.load_adapter = peft_adapter_loaded
        module.Swift.prepare_model = staticmethod(prepared)
        module.Swift.from_pretrained = staticmethod(reloaded)
        torch.allclose, torch.isclose = traced_allclose, traced_isclose
        plugin.emit('fixture', node_id=item.nodeid,
                    device_change='model/input/injected and restored adapters on cuda:0',
                    original_test_source_unchanged=True)
        try:
            outcome=yield
            if outcome.excinfo is None:
                assert captured and comparison_count==120,(captured,comparison_count)
                plugin.emit('capture_complete',comparison_count=comparison_count)
        finally:
            module.Model, module.Preprocessor = model_factory, preprocessor_factory
            module.SbertForSequenceClassification = sbert_factory
            module.PeftModel.from_pretrained = peft_reload
            module.PeftModel.load_adapter = peft_load_adapter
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
    with tempfile.TemporaryDirectory(prefix='swift-state7-gpu-') as directory:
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
