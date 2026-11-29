"""Compare the grouped MoE operator with native PyTorch BF16 reference values."""
import json
from pathlib import Path


def run():
    import torch

    a = (torch.arange(32, device="cuda").reshape(4, 8) % 5 - 2).to(torch.bfloat16).requires_grad_()
    b = (torch.arange(256, device="cuda").reshape(4, 8, 8) % 7 - 3).to(torch.bfloat16).requires_grad_()
    offsets = torch.tensor([0, 2, 2, 4], dtype=torch.int32, device="cuda")
    operator = getattr(torch.nn.functional, "grouped_mm", torch._grouped_mm)
    expected = json.loads(Path(__file__).with_name("zero3-grouped-mm-oracle.json").read_text())
    for weights, reference in zip((b, b.transpose(-2, -1)), expected):
        output = operator(a, weights, offs=offsets)
        a_grad, b_grad = torch.autograd.grad(output.float().sum(), (a, b))
        assert output.is_cuda and a_grad.is_cuda and b_grad.is_cuda
        assert [output.float().tolist(), a_grad.float().tolist(), b_grad.float().tolist()] == reference
    print("MOE_GROUPED_MM_CUDA_EXACT forward/input_grad/weight_grad empty experts passed", flush=True)
