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
    'test_swift_lora_injection', 'test_swift_lora_injection_bf16')}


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
        # User-approved cross-framework L2 precision protocol. Original assertions unchanged.
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        native='/site-packages/torch/' in torch.__file__ and '/compat/' not in torch.__file__
        if item.name.endswith('_bf16'):
            if native:
                torch.backends.cuda.preferred_blas_library('cublaslt')
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=(False,False)
            else:
                # Classic cuBLAS uses full FP32 reductions; only native's Lt
                # side additionally disables split-K, per approved protocol.
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        settings=dict(matmul_tf32=bool(torch.backends.cuda.matmul.allow_tf32),cudnn_tf32=bool(torch.backends.cudnn.allow_tf32),float32_matmul_precision=torch.get_float32_matmul_precision(),preferred_blas=str(torch.backends.cuda.preferred_blas_library()),bf16_reduction=str(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction))
        assert not settings['matmul_tf32'] and not settings['cudnn_tf32'] and settings['float32_matmul_precision']=='highest',settings
        if native and item.name.endswith('_bf16'):
            assert 'cublaslt' in settings['preferred_blas'].lower(),settings
            assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False,settings
        plugin.emit('approved_precision_protocol',node_id=item.nodeid,native=native,settings=settings,approval='user explicitly approved unified precision and PyTorch2.11 dtype tolerances;oldfailuresretained',extra_L2_tolerances={'float32':{'rtol':1.3e-6,'atol':1e-5},'bfloat16':{'rtol':0.016,'atol':1e-5}},official_assertions_unchanged=True)
        module = item.module
        model_factory, preprocessor_factory = module.Model, module.Preprocessor
        prepare, reload_model = module.Swift.prepare_model, module.Swift.from_pretrained
        allclose, isclose = torch.allclose, torch.isclose
        original_file = Path(module.__file__).resolve()
        import hashlib
        assert hashlib.sha256(original_file.read_bytes()).hexdigest() == 'e20bb41f2a8f9cf56229e4c6d6259a4ab2a4a87c1feb8e2ec6be5c6b01143a86'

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
                assert len(trainable) == 72, len(trainable)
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

        comparison_index = 0

        def record_comparison(kind, original, a, b, args, kwargs, caller):
            nonlocal comparison_index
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
                assert a.numel() <= 65536 and b.numel() <= 65536
                if a.numel() <= 65536 and b.numel() <= 65536:
                    data.update(left=a.detach().cpu().tolist(), right=b.detach().cpu().tolist())
            if kind == 'isclose':
                import hashlib
                import numpy as np
                key = caller.f_locals.get('key')
                assert isinstance(key, str) and 'lora' in key, key
                folder = Path(os.environ['C_GPU_PLACEMENT_TRACE']).parent / (item.name + '-operands')
                folder.mkdir(exist_ok=True)
                artifact = folder / (str(comparison_index).zfill(4) + '.npz')
                assert not artifact.exists()
                comparison_index += 1
                # BF16 values are exactly representable as FP32; original GPU dtype is recorded above.
                left = a.detach().cpu().float().contiguous().numpy()
                right = b.detach().cpu().float().contiguous().numpy()
                assert np.isfinite(left).all() and np.isfinite(right).all()
                np.savez(artifact, left=left, right=right)
                data.update(key=key, capture_file=str(artifact.relative_to(folder.parent)),
                            capture_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())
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
