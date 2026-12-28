from types import FunctionType,MethodType
import torch

class Factory:
    def __init__(self,device):
        self.device=device
    def __getattr__(self,key):
        return getattr(torch,key)
    def arange(self,*args,**kwargs):
        kwargs.setdefault('device',self.device)
        return torch.arange(*args,**kwargs)

def bind(thinker,device):
    """Make implicit range factories follow the tensor owning the positions."""
    factory=Factory(device)
    for name in ('get_rope_index','get_llm_pos_ids_for_vision'):
        impl=getattr(thinker,name).__func__
        assert impl.__globals__['torch'] is torch
        scoped=FunctionType(impl.__code__,dict(impl.__globals__,torch=factory),
                            impl.__name__,impl.__defaults__,impl.__closure__)
        scoped.__kwdefaults__=impl.__kwdefaults__
        setattr(thinker,name,MethodType(scoped,thinker))
