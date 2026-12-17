"""Original CUDA DoRA conversion: align only random base and LoRA A/B, never derived magnitudes."""
import hashlib, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from run_upstream_tests import ROOT, SNAPSHOT, selection, execute
CASES={'test_save_to_peft_ok':(144,432)}
NODES={'tests/tuners/test_swift_base.py::TestSwift::'+case for case in CASES}

class Placement:
    def __init__(self): self.trace=Path(os.environ['C_GPU_PLACEMENT_TRACE'])
    def emit(self,kind,**data):
        with self.trace.open('a') as f:f.write(json.dumps(dict(kind=kind,**data),sort_keys=True)+'\n')

def hook(plugin):
    import pytest
    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(item):
        if item.nodeid not in NODES:
            yield
            return
        import torch
        module=item.module
        model_class=module.SbertForSequenceClassification
        original_isclose=torch.isclose
        original_prepare=module.Swift.prepare_model
        original_reload=module.Swift.from_pretrained
        original_peft_reload=module.PeftModel.from_pretrained
        original_test_file=item.function.__code__.co_filename
        original_load_adapter=module.PeftModel.load_adapter
        comparison_index=0
        original_source=Path(original_test_file).read_bytes()
        assert hashlib.sha256(original_source).hexdigest()=='e20bb41f2a8f9cf56229e4c6d6259a4ab2a4a87c1feb8e2ec6be5c6b01143a86'
        captured=set()
        def shared_initialization(model,scope):
            assert scope not in captured
            captured.add(scope)
            from safetensors.torch import load_file, save_file
            shared=Path(os.environ['C_GPU_SHARED_INITIALIZATION_DIR'])
            mode=os.environ['C_GPU_SHARED_INITIALIZATION_MODE']
            file=shared/(item.name+'-'+scope+'.safetensors')
            params=dict(model.state_dict()) if scope=='base' else {n:p for n,p in model.named_parameters() if '.lora_A.' in n or '.lora_B.' in n}
            if scope=='adapter':
                import numpy as np
                # DoRA magnitudes are computed state, never overwritten by controls.
                derived={n:p for n,p in model.named_parameters() if 'lora_magnitude_vector' in n}
                assert len(derived)==72
                assert all(np.count_nonzero(p.detach().cpu().numpy())==0 for n,p in params.items() if '.lora_B.' in n)
                plugin.emit('dora_derived_initialization',magnitude_tensors=len(derived),magnitude_replayed=False,base_control_precedes_prepare=True,lora_B_all_zero=True)
            expected=202 if scope=='base' else CASES[item.name][0]
            assert len(params)==expected,(scope,len(params))
            if mode=='capture':
                shared.mkdir(parents=True,exist_ok=True);assert not file.exists()
                needed=sum(p.numel()*p.element_size() for p in params.values())
                assert shutil.disk_usage(shared).free >= needed+536870912, 'Keep >=512MiB persistent free space'
                save_file({n:p.detach().cpu().contiguous().clone() for n,p in params.items()},str(file))
            else:
                assert mode=='replay';tensors=load_file(str(file));assert set(tensors)==set(params)
                with torch.no_grad():
                    for name,p in params.items():
                        source=tensors[name]
                        assert list(p.shape)==list(source.shape) and p.dtype==source.dtype
                        p.copy_(source.to('cuda:0'))
            plugin.emit('shared_initialization',node_id=item.nodeid,mode=mode,
                        tensor_count=len(params),names=sorted(params),
                        artifact_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                        scope=scope,
                        original_source_sha256=hashlib.sha256(original_source).hexdigest())
        def prepare(*args,**kwargs):
            top_level=sys._getframe(1).f_code.co_filename==original_test_file
            if top_level:
                config=kwargs.get('config',args[1] if len(args)>1 else None)
                assert isinstance(config,dict) and set(config)=={'default','lora'}
                assert all(value.use_dora for value in config.values())
            model=placed(original_prepare)(*args,**kwargs)
            if top_level:shared_initialization(model,'adapter')
            return model
        def placed(call):
            def invoke(*args,**kwargs):
                model=call(*args,**kwargs).to("cuda")
                devices=sorted({str(p.device) for p in model.parameters()})
                plugin.emit("model_after_adapter_placement",parameter_devices=devices)
                assert devices and all(d.startswith("cuda") for d in devices),devices
                return model
            return invoke
        class ModelOnCuda:
            def __new__(cls,*args,**kwargs):
                model=model_class(*args,**kwargs).to('cuda')
                devices=sorted({str(p.device) for p in model.parameters()})
                plugin.emit('model_after_placement',parameter_devices=devices)
                assert devices and all(d.startswith('cuda') for d in devices),devices
                if 'base' not in captured:shared_initialization(model,'base')
                return model
        def load_adapter(model,*args,**kwargs):
            result=original_load_adapter(model,*args,**kwargs)
            placed(lambda:model)()
            return result
        def traced_isclose(a,b,*args,**kwargs):
            nonlocal comparison_index
            if sys._getframe(1).f_code.co_filename != original_test_file:
                return original_isclose(a,b,*args,**kwargs)
            ad,bd=str(a.device),str(b.device)
            assert ad.startswith('cuda') and bd.startswith('cuda'),(ad,bd)
            result=original_isclose(a,b,*args,**kwargs)
            key=sys._getframe(1).f_locals.get('key');assert isinstance(key,str)
            import numpy as np
            values=[]
            for value in (a,b):
                array=value.detach().cpu().contiguous().numpy()
                assert np.isfinite(array).all()
                file=plugin.trace.parent/('operand-'+str(comparison_index+1)+'-'+str(len(values))+'.npy')
                assert not file.exists();np.save(file,array,allow_pickle=False)
                values.append(dict(file=file.name,dtype=str(value.dtype),numpy_dtype=array.dtype.str,
                                   shape=list(array.shape),finite=True,
                                   sha256=hashlib.sha256(array.tobytes(order='C')).hexdigest(),
                                   numel=int(array.size)))
            comparison_index+=1
            plugin.emit('original_assertion_isclose',node_id=item.nodeid,key=key,
                        original_line=sys._getframe(1).f_lineno,
                        left_device=ad,right_device=bd,left=values[0],right=values[1],
                        storage='complete contiguous value bytes hashed;no raw operand truncation')
            return result
        module.SbertForSequenceClassification=ModelOnCuda
        module.PeftModel.load_adapter=load_adapter
        torch.isclose=traced_isclose
        module.Swift.prepare_model=prepare
        module.Swift.from_pretrained=placed(original_reload)
        module.PeftModel.from_pretrained=placed(original_peft_reload)
        plugin.emit('fixture',device_change='Sbert model and deepcopy on cuda',original_test_file_unchanged=True)
        try:
            outcome=yield
            if outcome.excinfo is None:
                assert comparison_index==432,comparison_index
                plugin.emit('capture_complete',comparisons=comparison_index,magnitudes_replayed=False)
        finally:
            module.SbertForSequenceClassification=model_class
            module.PeftModel.load_adapter=original_load_adapter
            torch.isclose=original_isclose
            module.Swift.prepare_model=original_prepare
            module.Swift.from_pretrained=original_reload
            module.PeftModel.from_pretrained=original_peft_reload
    return pytest_runtest_call

def worker(backend,device,output,node):
    import pytest
    p=Placement();p.pytest_runtest_call=hook(p)
    original=pytest.main
    pytest.main=lambda args,plugins=None:original(args,plugins=(plugins or [])+[p])
    try:return execute(backend,device,output,[node])
    finally:pytest.main=original

def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--backend',choices=['jittor','torch'],required=True)
    p.add_argument('--device',choices=['cuda'],required=True)
    p.add_argument('--node',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args();assert a.node in NODES;selection(None,[a.node]);assert not Path(a.output).exists()
    with tempfile.TemporaryDirectory(prefix='swift-official-gpu-') as directory:
        work=Path(directory);shutil.copytree(SNAPSHOT/'tests',work/'tests');shutil.copy2(ROOT/'upstream/runner.ini',work/'pytest.ini')
        env=os.environ.copy();env.pop('PYTEST_ADDOPTS',None);env.pop('PYTEST_PLUGINS',None)
        env.update(PYTHONDONTWRITEBYTECODE='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MODELSCOPE_OFFLINE='1')
        env['PYTHONPATH']=os.pathsep.join(filter(None,[str(Path(__file__).resolve().parent),env.get('PYTHONPATH'),str(ROOT/'tools'),str(work)]))
        command=[sys.executable,'-u','-c','from run_gpu_fixture import worker; import sys; raise SystemExit(worker(*sys.argv[1:]))',a.backend,a.device,str(Path(a.output).resolve()),a.node]
        return subprocess.run(command,env=env,cwd=work,check=False).returncode
if __name__=='__main__':raise SystemExit(main())
