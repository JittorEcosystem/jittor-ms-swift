from vllm.model_executor.models.qwen2_vl import QuickGELU, UpstreamQuickGELU
import torch, jittor as jt
try:
    torch.ops._C.gelu_quick
except AttributeError as error:
    print('reproduced',error)
else:
    raise AssertionError('recheck ops')
op=QuickGELU()
for dtype in (torch.float32, torch.bfloat16):
    for n in (1,8192,8193):
        x=(torch.arange(n*8,dtype=torch.float32).reshape(n,8)%257-128).to(dtype)/16
        x.sync()
        y=op(x).sync()
        z=UpstreamQuickGELU.forward_native(None,x).sync()
        assert isinstance(y,jt.Var) and y.dtype==dtype and y.shape==x.shape
        print(x.dtype,y.dtype,z.dtype,torch.equal(y,z),torch.isfinite(y).all().item(),y.float().flatten()[:6],z.float().flatten()[:6],(y.float()-z.float()).abs().max().item())
        assert (y.float()-z.float()).abs().max().item()==0 and torch.isfinite(y).all().item()
        print('PASS',dtype,n)
