"""Check Liger's masked fused loss and hidden-state gradient before loading weights."""
import json
from pathlib import Path


def run():
    import torch
    from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss

    values = ((torch.arange(48, device="cuda").reshape(6, 8) % 7 - 3).float() / 8)
    hidden = values.to(torch.bfloat16).requires_grad_()
    values = ((torch.arange(128, device="cuda").reshape(16, 8) % 11 - 5).float() / 8)
    weights = values.to(torch.bfloat16)
    labels = torch.tensor([0, -100, 7, 15, -100, 3], dtype=torch.long, device="cuda")
    fused = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, return_token_accuracy=True)
    result = fused(weights, hidden, labels)
    gradient, = torch.autograd.grad(result.loss, (hidden,))
    expected = json.loads(Path(__file__).with_name("zero3-liger-oracle.json").read_text())
    assert result.loss.is_cuda and gradient.is_cuda
    assert abs(result.loss.item() - expected["loss"]) < 0.01
    assert abs(result.token_accuracy.item() - expected["accuracy"]) < 1e-6
    assert torch.allclose(gradient.float(), torch.tensor(expected["gradient"], device="cuda"),
                          atol=0.002, rtol=0.02)
    assert gradient[1].abs().sum().item() == 0 and gradient[4].abs().sum().item() == 0
    print("LIGER_FUSED_LOSS_CUDA masked loss/accuracy/input_grad passed", flush=True)
