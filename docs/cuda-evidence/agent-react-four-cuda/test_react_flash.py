import torch
import jittor as jt
from flash_attn import flash_attn_varlen_func, flashattn_jittor_backend

assert jt.flags.use_cuda and torch.cuda.is_available()
q = torch.randn(32, 12, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(32, 2, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
v = torch.randn_like(k).requires_grad_()
offsets = torch.tensor([0, 13, 32], device='cuda', dtype=torch.int32)
out = flash_attn_varlen_func(q, k, v, offsets, offsets, 19, 19, causal=True)
grads = torch.autograd.grad(out.float().square().mean(), (q, k, v))
assert out.device.type == 'cuda' and torch.isfinite(out).all().item()
for grad in grads:
    assert grad.device.type == 'cuda' and torch.isfinite(grad).all().item()
    assert grad.abs().max().item() > 0
backend = flashattn_jittor_backend()
assert backend not in ('math', None), backend
print('REACT_FLASH_BACKWARD_PASS', backend, flush=True)
