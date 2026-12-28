"""Wait for both checkpoint tensors before calling the upstream MXFP4 packer."""
from pathlib import Path
import hashlib,functools

def install():
    import torch
    import transformers.integrations as api
    from transformers.integrations import mxfp4 as mx
    assert hashlib.sha256(Path(mx.__file__).read_bytes()).hexdigest()=='cac7e6ce1ae495f04b4c05c0443e88e1c9796dc1b29eec853c7449d30edc8b31'
    original=mx.load_and_swizzle_mxfp4
    assert api.load_and_swizzle_mxfp4 is original
    @functools.wraps(original)
    def receive(module,param_name,param_value,target_device,triton_kernels_hub,**kwargs):
        assert isinstance(module,mx.Mxfp4GptOssExperts) and kwargs.get('device_mesh') is None
        name=param_name.rsplit('.',1)[-1]
        proj,kind=name.rsplit('_',1)
        assert proj in ('gate_up_proj','down_proj') and kind in ('blocks','scales')
        assert param_value.dtype==torch.uint8 and param_value.device.type!='meta'
        assert tuple(param_value.shape)==tuple(getattr(module,name).shape)
        pending=module.__dict__.setdefault('_received_mx',{})
        if proj not in pending:
            setattr(module,name,torch.nn.Parameter(param_value,requires_grad=False))
            pending[proj]=kind
            return
        assert pending.pop(proj)!=kind
        result=original(module,param_name,param_value,target_device,triton_kernels_hub,**kwargs)
        assert getattr(module,proj).storage.data.dtype==torch.uint8
        return result
    api.load_and_swizzle_mxfp4=mx.load_and_swizzle_mxfp4=receive
