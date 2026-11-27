import os
import torch
import torch.nn.functional as F

_ROWS = 128

class ChunkedTokenCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels):
        ctx.save_for_backward(logits, labels)
        chunks = [
            F.cross_entropy(logits[start:start + _ROWS].float(),
                            labels[start:start + _ROWS],
                            ignore_index=-100, reduction='none')
            for start in range(0, logits.shape[0], _ROWS)
        ]
        return torch.cat(chunks)

    @staticmethod
    def backward(ctx, grad_output):
        logits, labels = ctx.saved_tensors
        if os.environ.get('MSW_REACT_CLEAN_ALLOCATOR') == '1':
            import jittor as jt
            jt.clean()
        result = torch.empty_like(logits)
        for start in range(0, logits.shape[0], _ROWS):
            end = start + _ROWS
            scores = logits[start:end].float()
            target = labels[start:end]
            valid = target != -100
            safe = torch.where(valid, target, 0).unsqueeze(1)
            grad = scores.softmax(dim=1)
            grad.scatter_add_(1, safe, -torch.ones_like(safe, dtype=grad.dtype))
            grad = torch.where(valid.unsqueeze(1), grad * grad_output[start:end, None], 0)
            result[start:end].copy_(grad.to(logits.dtype))
        return result, None

def per_token_loss_func(outputs, labels, enable_dft_loss=False, **kwargs):
    logits = outputs.logits
    targets = torch.roll(labels, shifts=-1, dims=-1).view(-1).to(logits.device)
    loss = ChunkedTokenCrossEntropy.apply(logits.reshape(-1, logits.shape[-1]), targets)
    if enable_dft_loss:
        loss = loss * torch.exp(-loss.detach())
    return loss
