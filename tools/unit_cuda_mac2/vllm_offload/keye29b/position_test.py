import torch, numpy as np
from vllm.v1.utils import CpuGpuBuffer
from positions import original,write
buf=CpuGpuBuffer((3,32769),dtype=torch.int64,device='cpu',pin_memory=False)
print('buffer',type(buf.np),buf.np.dtype)
try: original(buf.np,0,-5,752,1)
except TypeError as e:print('reproduced',e)
else:raise AssertionError('unexpected buffer implementation')
for off,n,start,delta in [(0,1,752,-702),(1,0,753,-13),(7,41,128,2),(32767,1,32767,-2),(17,257,1234,-8)]:
    ref=np.full((3,32769),-99,dtype=np.int64)
    buf.cpu.fill_(-99)
    original(ref,off,delta,start,n)
    write(buf.np,off,delta,start,n)
    assert np.array_equal(ref,buf.cpu.numpy())
    assert np.array_equal(ref,buf.np.numpy())
    print('PASS buffer',off,n,start,delta)
