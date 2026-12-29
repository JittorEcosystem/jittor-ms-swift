def install():
    from vllm.v1 import serial_utils as wire
    import torch
    orig=wire.tensor_data
    if getattr(orig,'_cpu_scalar_view',False):
        return
    def tensor_data(tensor):
        if tensor.is_cpu and tuple(tensor.shape)==():
            return orig(tensor.reshape(1))
        return orig(tensor)
    tensor_data._cpu_scalar_view=True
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
    for dtype in (torch.bfloat16,torch.float16,torch.float32,torch.int32,torch.int64):
        for x in (1,-2,0,[1]):
            a=torch.tensor(x,dtype=dtype)
            b=dec.decode(enc.encode(a))
            assert a.dtype==b.dtype and tuple(a.shape)==tuple(b.shape)
            assert torch.equal(a.reshape(-1).view(torch.uint8),b.reshape(-1).view(torch.uint8))
        print('PASS scalar bytes',str(dtype))
