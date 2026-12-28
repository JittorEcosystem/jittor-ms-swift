import frame_guard
import os, sys, json, ctypes
from pathlib import Path
import torch, jittor as jt
from jittor_vllm import runtime, worker
out=Path(os.environ['OUT'])
def check():
    runtime._assert_frontend(jt,torch)
    assert issubclass(torch.Tensor,jt.Var) and 'libtorch_cuda' not in Path('/proc/self/maps').read_text()
    assert jt.core.backend_fallback_count()==0
check()
original_boot=worker.bootstrap
def observe():
    original_boot()
    import positions
    check()
    assert worker._STATE and jt.flags.use_cuda
    (out/f'bootstrap-{os.getpid()}.json').write_text(json.dumps(worker._STATE,default=str))
worker.bootstrap=observe
import frame_input
from swift import DeployArguments
original_init=DeployArguments.__init__
def configure(self,*a,**kw):
    assert kw['model']=='Qwen/Qwen2-VL-7B-Instruct' and kw['infer_backend']=='vllm'
    kw.update(vllm_enforce_eager=True,vllm_engine_kwargs=dict(compilation_config=dict(mode=0),
        attention_config=dict(backend='TRITON_ATTN'),async_scheduling=False,
        worker_extension_cls='jittor_vllm.worker.RuntimeEvidenceExtension'))
    original_init(self,*a,**kw)
    assert self.vllm_gpu_memory_utilization==0.9 and self.vllm_max_model_len is None and self.vllm_enforce_eager
    (out/'config.json').write_text(json.dumps(dict(kw,port=self.port),indent=2))
DeployArguments.__init__=configure

def main():
    if '--offline' in sys.argv:
        runtime._install_adapter_patches()
        from vllm.config import CompilationConfig,AttentionConfig
        from vllm.model_executor.models import qwen2_vl
        assert Path(qwen2_vl.__file__).resolve()==Path('qwen2_vl.py').resolve()
        args=DeployArguments(model='Qwen/Qwen2-VL-7B-Instruct',infer_backend='vllm',verbose=False)
        print(CompilationConfig(mode=0).mode,AttentionConfig(backend='TRITON_ATTN').backend,args.port)
        return 0
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
    if '--device-preflight' in sys.argv:
        import uuid
        driver=ctypes.CDLL('libcuda.so.1')
        n=ctypes.c_int()
        uid=ctypes.create_string_buffer(16)
        assert driver.cuInit(0)==driver.cuDeviceGetCount(ctypes.byref(n))==0 and n.value==1
        assert driver.cuDeviceGetUuid(uid,0)==0
        actual='GPU-'+str(uuid.UUID(bytes=uid.raw))
        assert actual==os.environ['B_ALLOCATED_UUID']
        with jt.runtime.scope(use_cuda=1,device_id=0,backend_fallback='error'):
            assert jt.flags.use_cuda
            check()
            print(actual,n.value,torch.__file__,jt.flags.use_cuda,flush=True)
        return 0
    import pytest
    rc=pytest.main([str(Path(os.environ['S'])/'tests/deploy/test_logprobs.py')+'::test_vllm_vlm',
                    '-q','-s','-p','no:cacheprovider','--junitxml='+str(out/'official-original.xml')])
    check()
    (out/'pytest-end.json').write_text(json.dumps(dict(pytest_exit=int(rc),fallback=jt.core.backend_fallback_count())))
    return int(rc)
if __name__=='__main__':
    raise SystemExit(main())
