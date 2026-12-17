"""Run fixed PEFT LoRA injection original with explicit model CUDA placement."""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from run_upstream_tests import ROOT, SNAPSHOT, selection, execute
NODE='tests/tuners/test_peft.py::TestPeft::test_peft_lora_injection'

class Placement:
    def __init__(self): self.trace=Path(os.environ['C_GPU_PLACEMENT_TRACE'])
    def emit(self,kind,**data):
        with self.trace.open('a') as f:f.write(json.dumps(dict(kind=kind,**data),sort_keys=True)+'\n')

def hook(plugin):
    import pytest
    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(item):
        if item.nodeid!=NODE:
            yield
            return
        import torch
        module=item.module
        model_class=module.SbertForSequenceClassification
        original_isclose=torch.isclose
        class ModelOnCuda:
            def __new__(cls,*args,**kwargs):
                model=model_class(*args,**kwargs).to('cuda')
                devices=sorted({str(p.device) for p in model.parameters()})
                plugin.emit('model_after_placement',parameter_devices=devices)
                assert devices and all(d.startswith('cuda') for d in devices),devices
                return model
        def traced_isclose(a,b,*args,**kwargs):
            ad,bd=str(a.device),str(b.device)
            plugin.emit('original_assertion_isclose',left_device=ad,right_device=bd,left_shape=list(a.shape),right_shape=list(b.shape))
            assert ad.startswith('cuda') and bd.startswith('cuda'),(ad,bd)
            return original_isclose(a,b,*args,**kwargs)
        module.SbertForSequenceClassification=ModelOnCuda
        torch.isclose=traced_isclose
        plugin.emit('fixture',device_change='Sbert model and deepcopy on cuda',original_test_file_unchanged=True)
        try:yield
        finally:
            module.SbertForSequenceClassification=model_class
            torch.isclose=original_isclose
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
    a=p.parse_args();assert a.node==NODE;selection(None,[a.node]);assert not Path(a.output).exists()
    with tempfile.TemporaryDirectory(prefix='swift-official-gpu-') as directory:
        work=Path(directory);shutil.copytree(SNAPSHOT/'tests',work/'tests');shutil.copy2(ROOT/'upstream/runner.ini',work/'pytest.ini')
        env=os.environ.copy();env.pop('PYTEST_ADDOPTS',None);env.pop('PYTEST_PLUGINS',None)
        env.update(PYTHONDONTWRITEBYTECODE='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MODELSCOPE_OFFLINE='1')
        env['PYTHONPATH']=os.pathsep.join(filter(None,[str(Path(__file__).resolve().parent),env.get('PYTHONPATH'),str(ROOT/'tools'),str(work)]))
        command=[sys.executable,'-u','-c','from run_gpu_fixture import worker; import sys; raise SystemExit(worker(*sys.argv[1:]))',a.backend,a.device,str(Path(a.output).resolve()),a.node]
        return subprocess.run(command,env=env,cwd=work,check=False).returncode
if __name__=='__main__':raise SystemExit(main())
