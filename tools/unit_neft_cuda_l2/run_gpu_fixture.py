"""Pinned NEFT originals with explicit CUDA model/input/adapter placement."""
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

FILE = 'tests/tuners/test_neft.py'
NODES = {FILE + '::TestNEFT::' + name for name in ('test_neft', 'test_neft_lora')}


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
        model_factory, preprocessor_factory = module.AutoModel, module.Preprocessor
        prepare, reload_model = module.Swift.prepare_model, module.Swift.from_pretrained
        allclose, isclose = torch.allclose, torch.isclose
        original_file = Path(module.__file__).resolve()
        assert hashlib.sha256(original_file.read_bytes()).hexdigest() == 'c6d359f960727eb4f320ecb6f6976780bd2c8dfe442efbad71f5b909716c1eee'
        import numpy as np
        import swift.tuners.neftune as neftune
        neft_source = Path(neftune.__file__).resolve()
        plugin.emit('neft_source',sha256=hashlib.sha256(neft_source.read_bytes()).hexdigest())
        uniform = torch.Tensor.uniform_
        shared = Path(os.environ['C_GPU_SHARED_INITIALIZATION_DIR'])
        mode = os.environ['C_GPU_SHARED_INITIALIZATION_MODE']
        noise_index = 0
        comparison_index = 0
        adapter_captured = False
        def tensor_hash(value):
            array = value.detach().cpu().contiguous().numpy()
            assert np.isfinite(array).all()
            return dict(shape=list(array.shape),dtype=str(value.dtype).removeprefix('torch.'),
                        numpy_dtype=array.dtype.str,numel=int(array.size),finite=True,
                        sha256=hashlib.sha256(array.tobytes(order='C')).hexdigest())
        def aligned_uniform(value,*args,**kwargs):
            nonlocal noise_index
            caller = inspect.currentframe().f_back
            result = uniform(value,*args,**kwargs)
            if Path(caller.f_code.co_filename).resolve() != neft_source:
                return result
            assert caller.f_code.co_name == 'neftune_hook'
            assert str(result.device) == 'cuda:0'
            noise_index += 1
            file = shared/(item.name+'-noise-'+str(noise_index)+'.npz')
            low,high = [float(x.item()) if hasattr(x,'item') else float(x) for x in args[:2]]
            assert not kwargs and len(args)==2
            if mode=='capture':
                shared.mkdir(parents=True,exist_ok=True);assert not file.exists()
                np.savez(file,noise=result.detach().cpu().numpy(),bounds=np.array([low,high]))
            else:
                assert mode=='replay'
                with np.load(file,allow_pickle=False) as control:
                    array=control['noise'];bounds=control['bounds']
                    assert list(array.shape)==list(result.shape)
                    assert array.dtype.name==str(result.dtype).removeprefix('torch.')
                    np.testing.assert_allclose([low,high],bounds,rtol=1e-7,atol=0)
                    assert np.isfinite(array).all() and array.min()>=bounds[0] and array.max()<=bounds[1]
                    with torch.no_grad():result.copy_(torch.tensor(array,device='cuda:0',dtype=result.dtype))
            plugin.emit('shared_noise',index=noise_index,mode=mode,bounds=[low,high],
                        artifact_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),**tensor_hash(result))
            return result
        def align_adapter(model):
            nonlocal adapter_captured
            if item.name!='test_neft_lora':return
            assert not adapter_captured;adapter_captured=True
            from safetensors.torch import load_file,save_file
            params={n:p for n,p in model.named_parameters() if 'lora_' in n}
            assert len(params)==72,len(params)
            file=shared/(item.name+'-adapter.safetensors')
            if mode=='capture':
                shared.mkdir(parents=True,exist_ok=True);assert not file.exists()
                save_file({n:p.detach().cpu().contiguous().clone() for n,p in params.items()},str(file))
            else:
                assert mode=='replay';control=load_file(str(file));assert set(control)==set(params)
                with torch.no_grad():
                    for name,value in params.items():
                        source=control[name]
                        assert list(value.shape)==list(source.shape),(name,list(value.shape),list(source.shape))
                        assert str(value.dtype).removeprefix('torch.')==str(source.dtype).removeprefix('torch.'),(name,str(value.dtype),str(source.dtype))
                        value.copy_(source.to('cuda:0'))
            plugin.emit('shared_adapter',mode=mode,tensor_count=len(params),artifact_sha256=hashlib.sha256(file.read_bytes()).hexdigest())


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
                model=place(model_factory.from_pretrained(*args, **kwargs), 'loaded_model')
                if args and args[0]=='AI-ModelScope/bert-base-uncased':
                    plugin.emit('base_full_state',tensors={n:tensor_hash(v) for n,v in model.state_dict().items()})
                return model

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
            if direct:align_adapter(model)
            return model

        def reloaded(*args, **kwargs):
            return place(reload_model(*args, **kwargs), 'reloaded_model')

        def record_comparison(kind, original, a, b, args, kwargs, caller):
            if Path(caller.f_code.co_filename).resolve() != original_file:
                return original(a, b, *args, **kwargs)
            nonlocal comparison_index
            comparison_index+=1
            devices = [str(a.device), str(b.device)]
            assert devices == ['cuda:0', 'cuda:0'], devices
            result = original(a, b, *args, **kwargs)
            data = dict(node_id=item.nodeid, line=caller.f_lineno, devices=devices,
                        left_shape=list(a.shape), right_shape=list(b.shape),
                        left_dtype=str(a.dtype), right_dtype=str(b.dtype))
            data.update(index=comparison_index,left=tensor_hash(a),right=tensor_hash(b))
            if kind == 'allclose':
                data['result'] = bool(result)
                root=Path(os.environ['C_GPU_PLACEMENT_TRACE']).parent
                for side,value in [('left',a),('right',b)]:
                    file=root/(item.name+'-operand-'+str(comparison_index)+'-'+side+'.npy')
                    assert not file.exists()
                    np.save(file,value.detach().cpu().numpy(),allow_pickle=False)
                    data[side]['file']=file.name
            plugin.emit(kind, **data)
            return result

        def traced_allclose(a, b, *args, **kwargs):
            return record_comparison('allclose', allclose, a, b, args, kwargs,
                                     inspect.currentframe().f_back)

        def traced_isclose(a, b, *args, **kwargs):
            return record_comparison('isclose', isclose, a, b, args, kwargs,
                                     inspect.currentframe().f_back)

        module.AutoModel, module.Preprocessor = ModelOnCuda, PreprocessorOnCuda
        module.Swift.prepare_model = staticmethod(prepared)
        module.Swift.from_pretrained = staticmethod(reloaded)
        torch.allclose, torch.isclose = traced_allclose, traced_isclose
        torch.Tensor.uniform_ = aligned_uniform
        plugin.emit('fixture', node_id=item.nodeid,
                    device_change='model/input/injected and restored adapters on cuda:0',
                    original_test_source_unchanged=True)
        try:
            outcome=yield
            if outcome.excinfo is None:
                expected_noise=1 if item.name=='test_neft' else 2
                assert noise_index==expected_noise,(item.name,noise_index)
                plugin.emit('capture_complete',noise_count=noise_index,comparison_count=comparison_index)
        finally:
            module.AutoModel, module.Preprocessor = model_factory, preprocessor_factory
            module.Swift.prepare_model = staticmethod(prepare)
            module.Swift.from_pretrained = staticmethod(reload_model)
            torch.allclose, torch.isclose = allclose, isclose
            torch.Tensor.uniform_ = uniform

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
    with tempfile.TemporaryDirectory(prefix='swift-neft-gpu-') as directory:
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
