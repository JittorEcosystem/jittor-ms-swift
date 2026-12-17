"""Fixed original ViT ResTuning test with explicit CUDA model/input fixture."""
import inspect
import hashlib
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
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        settings=dict(matmul_tf32=bool(torch.backends.cuda.matmul.allow_tf32),cudnn_tf32=bool(torch.backends.cudnn.allow_tf32),float32_matmul_precision=torch.get_float32_matmul_precision())
        assert not settings['matmul_tf32'] and not settings['cudnn_tf32'] and settings['float32_matmul_precision']=='highest',settings
        emit('approved_precision_protocol',node_id=item.nodeid,settings=settings,extra_L2_tolerances={'float32':{'rtol':1.3e-6,'atol':1e-5}},official_assertions_unchanged=True)
        from transformers import AutoModelForImageClassification
        factory = AutoModelForImageClassification.from_pretrained
        module = item.module
        prepare, reload = module.Swift.prepare_model, module.Swift.from_pretrained
        isclose = torch.isclose
        original_file = Path(module.__file__).resolve()
        assert hashlib.sha256(original_file.read_bytes()).hexdigest()=='090fca2eece10f4902ac0e709db258722ef5fee90a5ed5e4bcc5f16f64b17f47'
        import numpy as np
        mode=os.environ['C_GPU_SHARED_INITIALIZATION_MODE']
        shared=Path(os.environ['C_GPU_SHARED_INITIALIZATION_DIR'])
        prepare_index=0
        comparison_index=0
        def digest(value):
            array=value.detach().cpu().contiguous().numpy()
            assert np.isfinite(array).all()
            return dict(shape=list(array.shape),dtype=str(value.dtype).removeprefix('torch.'),numpy_dtype=array.dtype.str,numel=int(array.size),sha256=hashlib.sha256(array.tobytes()).hexdigest())
        def align_new_parameters(model,old_ids):
            nonlocal prepare_index
            from safetensors.torch import save_file,load_file
            prepare_index+=1
            params={n:p for n,p in model.named_parameters() if id(p) not in old_ids}
            assert params and len(params)<len(list(model.named_parameters())),list(params)
            file=shared/('vit-prepare-'+str(prepare_index)+'.safetensors')
            if mode=='capture':
                shared.mkdir(parents=True,exist_ok=True);assert not file.exists()
                needed=sum(p.numel()*p.element_size() for p in params.values())
                assert shutil.disk_usage(shared).free>=needed+536870912
                save_file({n:p.detach().cpu().contiguous().clone() for n,p in params.items()},str(file))
            else:
                assert mode=='replay';control=load_file(str(file));assert set(params)==set(control),(set(params)-set(control),set(control)-set(params))
                with torch.no_grad():
                    for name,value in params.items():
                        ref=control[name]
                        assert list(value.shape)==list(ref.shape),(name,list(value.shape),list(ref.shape))
                        assert str(value.dtype).removeprefix('torch.')==str(ref.dtype).removeprefix('torch.'),(name,str(value.dtype),str(ref.dtype))
                        value.copy_(ref.to('cuda:0'))
            emit('shared_initialization',index=prepare_index,mode=mode,tensor_count=len(params),names=sorted(params),requires_grad={n:bool(p.requires_grad) for n,p in params.items()},numel=sum(p.numel() for p in params.values()),artifact_sha256=hashlib.sha256(file.read_bytes()).hexdigest())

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
            emit('forward_input', devices=devices, tensors=[digest(a) for a in values if hasattr(a,'device')])
            return values
        def loaded(*args, **kwargs):
            model = place(factory(*args, **kwargs), 'loaded_model')
            emit('base_full_state',tensors={n:digest(v) for n,v in model.state_dict().items()})
            model.register_forward_pre_hook(input_cuda)
            return model
        def prepared(*args, **kwargs):
            direct=Path(inspect.currentframe().f_back.f_code.co_filename).resolve()==original_file
            before={id(p) for p in args[0].parameters()} if direct else set()
            model=prepare(*args, **kwargs)
            # Identify newly injected parameters before device placement can
            # replace storage; base parameters retain their exact asset values.
            if direct:
                new_names={n for n,p in model.named_parameters() if id(p) not in before}
                assert new_names
                original_ids={id(p) for n,p in model.named_parameters() if n not in new_names}
            model=place(model, 'prepared_model')
            if direct:
                # Base objects on the same CUDA device should retain identity;
                # fail loudly if the frontend changes this ownership boundary.
                assert {n for n,p in model.named_parameters() if id(p) not in original_ids}==new_names
                align_new_parameters(model,original_ids)
            return model
        def reloaded(*args, **kwargs):
            return place(reload(*args, **kwargs), 'reloaded_model')
        def traced(a, b, *args, **kwargs):
            caller = inspect.currentframe().f_back
            if Path(caller.f_code.co_filename).resolve() != original_file:
                return isclose(a, b, *args, **kwargs)
            nonlocal comparison_index
            comparison_index+=1
            devices = [str(a.device), str(b.device)]
            assert devices == ['cuda:0', 'cuda:0'], devices
            result = isclose(a, b, *args, **kwargs)
            data = dict(line=caller.f_lineno, devices=devices, left_shape=list(a.shape),
                        right_shape=list(b.shape), left_dtype=str(a.dtype), right_dtype=str(b.dtype))
            root=Path(os.environ['C_GPU_PLACEMENT_TRACE']).parent
            data.update(index=comparison_index)
            for side,value in [('left',a),('right',b)]:
                file=root/('vit-operand-'+str(comparison_index)+'-'+side+'.npy')
                assert not file.exists();np.save(file,value.detach().cpu().numpy(),allow_pickle=False)
                data[side]=dict(digest(value),file=file.name)
            emit('isclose', **data)
            return result
        AutoModelForImageClassification.from_pretrained = staticmethod(loaded)
        module.Swift.prepare_model = staticmethod(prepared)
        module.Swift.from_pretrained = staticmethod(reloaded)
        torch.isclose = traced
        emit('fixture', original_source_unchanged=True,
             device_change='model, original forward arguments, injected/reloaded adapters to cuda:0')
        try:
            outcome=yield
            if outcome.excinfo is None:
                assert prepare_index==2 and comparison_index==2,(prepare_index,comparison_index)
                emit('capture_complete',prepare_count=prepare_index,comparison_count=comparison_index)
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
