import sys
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from chunked_react_loss import per_token_loss_func

device = sys.argv[1]
for dtype in (torch.float32, torch.bfloat16):
    torch.manual_seed(918)
    logits = torch.randn(1, 261, 73, device=device, dtype=dtype, requires_grad=True)
    labels = torch.randint(0, 73, (1, 261), device=device)
    labels[:, ::11] = -100
    weights = torch.rand(261, device=device)
    weights[::7] = 0
    target = labels.roll(-1, -1).reshape(-1)
    actual = per_token_loss_func(SimpleNamespace(logits=logits), labels)
    expected = F.cross_entropy(logits.float().reshape(-1, 73), target, ignore_index=-100, reduction='none')
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
    g1, = torch.autograd.grad((actual * weights).sum(), logits)
    g2, = torch.autograd.grad((expected * weights).sum(), logits)
    tolerance = 1e-6 if dtype == torch.float32 else 1e-3
    torch.testing.assert_close(g1, g2, rtol=tolerance, atol=tolerance)
    ignored = (target == -100) | (weights == 0)
    assert g1.reshape(-1, 73)[ignored].count_nonzero().item() == 0
    print(dtype, 'max_loss_error', (actual-expected).abs().max().item(),
          'max_grad_error', (g1-g2).abs().max().item(), flush=True)
