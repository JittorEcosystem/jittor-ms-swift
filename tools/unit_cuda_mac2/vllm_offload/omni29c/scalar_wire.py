def install():
    from vllm.v1 import serial_utils as wire
    import torch
    orig=wire.tensor_data
    if getattr(orig,'_bool_scalar_view',False):
        return
    def tensor_data(tensor):
        if tensor.is_cpu and tensor.dtype==torch.bool and tuple(tensor.shape)==():
            return orig(tensor.reshape(1))
        return orig(tensor)
    tensor_data._bool_scalar_view=True
    wire.tensor_data=tensor_data

def check():
    import torch
    from vllm.v1.serial_utils import MsgpackEncoder,MsgpackDecoder
    enc=MsgpackEncoder()
    dec=MsgpackDecoder(torch.Tensor)
    for x in (False,True,[False],[True,False]):
        a=torch.tensor(x,dtype=torch.bool)
        b=dec.decode(enc.encode(a))
        assert a.dtype==b.dtype and tuple(a.shape)==tuple(b.shape) and torch.equal(a,b)
        print('PASS wire',x,tuple(b.shape),str(b.dtype))
