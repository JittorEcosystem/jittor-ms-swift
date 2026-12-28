"""Chunk only the vocabulary-sized temporaries for native Qwen2 SFT."""
import torch
from torch.nn import functional as F

ROWS = 128

class SelectedLogProbs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, targets, ignore):
        ctx.save_for_backward(scores, targets)
        ctx.ignore = ignore
        out = scores.new_empty(targets.shape, dtype=torch.float32)
        for i in range(0, len(targets), ROWS):
            sl = slice(i, i + ROWS)
            out[sl] = -F.cross_entropy(scores[sl].float(), targets[sl], reduction='none', ignore_index=ignore)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, upstream):
        scores, targets = ctx.saved_tensors
        grad = torch.empty_like(scores)
        for i in range(0, len(targets), ROWS):
            sl = slice(i, i + ROWS)
            with torch.enable_grad():
                x = scores[sl].detach().float().requires_grad_(True)
                y = F.cross_entropy(x, targets[sl], reduction='none', ignore_index=ctx.ignore)
                dx, = torch.autograd.grad(y, x, -upstream[sl])
            grad[sl].copy_(dx)
            del dx, y, x
        return grad, None, None

def causal_loss(logits, labels, vocab_size, num_items_in_batch=None,
                ignore_index=-100, shift_labels=None, **kwargs):
    if shift_labels is None:
        shift_labels = F.pad(labels,(0,1),value=ignore_index)[...,1:].contiguous()
    scores = logits.view(-1,vocab_size)
    target = shift_labels.reshape(-1).to(scores.device)
    selected = SelectedLogProbs.apply(scores, target, ignore_index)
    # Jittor nll_loss treats a negative sentinel as an index.
    # The original Jittor cross_entropy zeros ignored rows and divides
    # the sum of losses by the number of valid targets.
    loss = (-selected).sum()
    if num_items_in_batch is None:
        valid = (target >= 0) & (target < vocab_size) & (target != ignore_index)
        return loss / valid.float().sum()
    if num_items_in_batch is not None:
        if torch.is_tensor(num_items_in_batch):
            num_items_in_batch = num_items_in_batch.to(loss.device)
        loss = loss / num_items_in_batch
    return loss

def install():
    from transformers.loss.loss_utils import LOSS_MAPPING, ForCausalLMLoss
    assert LOSS_MAPPING['ForCausalLM'] is ForCausalLMLoss
    LOSS_MAPPING['ForCausalLM'] = causal_loss
