"""Unchanged original module lookup on a fully CUDA-resident exact model."""
import argparse,hashlib,inspect,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
from run_upstream_tests import ROOT,SNAPSHOT,execute,selection
NODE='tests/utils/test_torch_utils.py::TestTorchUtils::test_find_sub_module'
SOURCE_SHA='9e7f0ff6c50a05e8a9673563bda1f6c6cd5b0f8eee28a5619c8d26bc805066ba'
def emit(kind,**fields):
    with Path(os.environ['C_GPU_PLACEMENT_TRACE']).open('a') as f:f.write(json.dumps(dict(kind=kind,**fields),sort_keys=True)+'\n')
def hook():
    import pytest
    @pytest.hookimpl(hookwrapper=True)
    def call(item):
        if item.nodeid!=NODE:
            yield
            return
        import torch
        module=item.module;factory=module.Model;lookup=module.find_sub_module
        source=Path(module.__file__).read_bytes();assert hashlib.sha256(source).hexdigest()==SOURCE_SHA
        assert torch.cuda.is_available() and torch.cuda.device_count()==1
        class ModelOnCuda:
            @staticmethod
            def from_pretrained(*args,**kwargs):
                assert args[0]=='damo/nlp_structbert_sentence-similarity_chinese-base'
                model=factory.from_pretrained(*args,**kwargs).to('cuda:0')
                params=list(model.parameters());buffers=list(model.buffers())
                assert params and all(str(p.device)=='cuda:0' for p in params+buffers)
                emit('cuda_model',parameter_count=len(params),buffer_count=len(buffers),parameter_devices=sorted({str(p.device) for p in params}),buffer_devices=sorted({str(p.device) for p in buffers}),parameter_dtypes=sorted({str(p.dtype).removeprefix('torch.') for p in params}),requested_model_id=args[0])
                return model
        def observed_lookup(model,name):
            result=lookup(model,name)
            values=result if isinstance(result,(tuple,list)) else [result]
            observations=[]
            for value in values:
                if hasattr(value,'parameters'):
                    observations.append(dict(module_type=type(value).__name__,parameter_devices=sorted({str(p.device) for p in value.parameters()})))
            emit('original_lookup',query=name,result_not_none=result is not None,result_type=type(result).__name__,returned_module_count=len(observations),returned_modules=observations,original_source_unchanged=True)
            return result
        module.Model=ModelOnCuda;module.find_sub_module=observed_lookup
        emit('fixture',original_node=NODE,source_sha256=SOURCE_SHA,change='original model loading entry only:to(cuda:0)',numerical_gradient_training_performance='N/A original only asserts module lookup presence')
        try:yield
        finally:module.Model=factory;module.find_sub_module=lookup
    return call
def worker(backend,output):
    import pytest
    class Observer:pass
    observer=Observer();observer.pytest_runtest_call=hook();main=pytest.main
    pytest.main=lambda args,plugins=None:main(args,plugins=(plugins or [])+[observer])
    try:return execute(backend,'cuda',output,[NODE])
    finally:pytest.main=main
def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['torch','jittor'],required=True);p.add_argument('--node',choices=[NODE],required=True);p.add_argument('--output',required=True);a=p.parse_args();selection(None,[a.node]);output=str(Path(a.output).resolve());assert not Path(output).exists()
    with tempfile.TemporaryDirectory(prefix='swift-find-submodule-cuda-') as directory:
        work=Path(directory);shutil.copytree(SNAPSHOT/'tests',work/'tests');shutil.copy2(ROOT/'upstream/runner.ini',work/'pytest.ini')
        env=os.environ.copy();env.pop('PYTEST_ADDOPTS',None);env.pop('PYTEST_PLUGINS',None)
        env.update(PYTHONDONTWRITEBYTECODE='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MODELSCOPE_OFFLINE='1')
        env['PYTHONPATH']=os.pathsep.join(filter(None,[str(Path(__file__).resolve().parent),env.get('PYTHONPATH'),str(ROOT/'tools'),str(work)]))
        return subprocess.run([sys.executable,'-u','-c','from run_gpu_fixture import worker;import sys;raise SystemExit(worker(*sys.argv[1:]))',a.backend,output],cwd=work,env=env,check=False).returncode
if __name__=='__main__':raise SystemExit(main())
