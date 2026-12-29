from functools import wraps
import time

def install():
    import jittor as jt
    import torch
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    if getattr(GPUModelRunner,'_mac2_observed',False):return
    def mark(name):
        print('KV boundary begin',name,time.monotonic(),flush=True)
        jt.sync_all()
        torch.cuda.synchronize()
        print('KV boundary complete',name,time.monotonic(),flush=True)
    def observe(fn):
        seen=False
        @wraps(fn)
        def checked(self,*a,**kw):
            nonlocal seen
            if seen or (fn.__name__=='_get_slot_mappings' and not getattr(self,'kv_cache_config',None)):
                return fn(self,*a,**kw)
            seen=True
            mark(fn.__name__+' before')
            result=fn(self,*a,**kw)
            if fn.__name__=='initialize_kv_cache_tensors':
                print('KV layers and shape',len(result),next(iter(result.values())).shape,flush=True)
            mark(fn.__name__+' after')
            return result
        return checked
    for method in ('initialize_kv_cache_tensors','initialize_kv_cache','_get_slot_mappings'):
        setattr(GPUModelRunner,method,observe(getattr(GPUModelRunner,method)))
    GPUModelRunner._mac2_observed=True
