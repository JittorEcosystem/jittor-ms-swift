"""Pinned Swift serialization and adapter originals with explicit CUDA model/input/adapter placement."""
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
NODES = {FILE + '::TestSwift::test_part'}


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
        import swift.tuners.utils as swift_utils
        original_load_disk = swift_utils.OffloadHelper.load_disk

        def meta_inventory(model):
            records = []
            for kind, iterator in (('parameter', model.named_parameters()),
                                   ('buffer', model.named_buffers())):
                for name, tensor in iterator:
                    records.append(dict(kind=kind, name=name,
                                        device=str(tensor.device),
                                        dtype=str(tensor.dtype),
                                        shape=list(tensor.shape),
                                        meta_storage=bool(getattr(tensor, '_is_meta_storage', False)),
                                        meta_mark=bool(getattr(tensor, '_jittor_torch_meta', False))))
            return records

        def traced_load_disk(helper, target, adapter_name, module_key):
            before = meta_inventory(target)
            result = original_load_disk(helper, target, adapter_name, module_key)
            after = meta_inventory(target)
            plugin.emit('offload_disk_restore_boundary', node_id=item.nodeid,
                        adapter_name=adapter_name, module_key=module_key,
                        before=before, after=after)
            return result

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
        module.SbertForSequenceClassification = SbertOnCuda
        module.PeftModel.from_pretrained = staticmethod(peft_reloaded)
        module.PeftModel.load_adapter = peft_adapter_loaded
        module.Swift.prepare_model = staticmethod(prepared)
        module.Swift.from_pretrained = staticmethod(reloaded)
        swift_utils.OffloadHelper.load_disk = traced_load_disk
        torch.allclose, torch.isclose = traced_allclose, traced_isclose
        plugin.emit('fixture', node_id=item.nodeid,
                    device_change='model/input/injected and restored adapters on cuda:0',
                    original_test_source_unchanged=True)
        try:
            yield
        finally:
            module.Model, module.Preprocessor = model_factory, preprocessor_factory
            module.SbertForSequenceClassification = sbert_factory
            module.PeftModel.from_pretrained = peft_reload
            module.PeftModel.load_adapter = peft_load_adapter
            module.Swift.prepare_model = staticmethod(prepare)
            module.Swift.from_pretrained = staticmethod(reload_model)
            swift_utils.OffloadHelper.load_disk = original_load_disk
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
    with tempfile.TemporaryDirectory(prefix='swift-part-gpu-') as directory:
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
            'from run_meta_restore_diagnostic import worker; import sys; raise SystemExit(worker(*sys.argv[1:]))',
            args.backend, output, args.node], cwd=work, env=env, check=False).returncode


if __name__ == '__main__':
    raise SystemExit(main())
