"""Keep the Torch CUDA cross-entropy autocast policy in FP32."""

from functools import wraps

import jittor as jt
import torch
from torch.nn import functional as F


_original = F.cross_entropy


@wraps(_original)
def _cross_entropy(input, target, weight=None, size_average=None, ignore_index=-100,
                   reduce=None, reduction="mean", label_smoothing=0.0):
    args = (target, weight, size_average, ignore_index, reduce, reduction, label_smoothing)
    if not input.is_cuda or input.dtype != torch.float32:
        return _original(input, *args)
    with torch.autocast(device_type="cuda", enabled=False), jt.flag_scope(amp_reg=0):
        return _original(input, *args)


F.cross_entropy = _cross_entropy


def normalize_loss(loss, batch_tokens, window_tokens):
    if not loss.is_cuda:
        return loss * (batch_tokens / window_tokens)
    with torch.autocast(device_type="cuda", enabled=False), jt.flag_scope(amp_reg=0):
        return loss * (batch_tokens / window_tokens)


def install_swift_loss_normalization():
    from swift.template.base import Template

    original = Template.compute_sft_loss

    @wraps(original)
    def compute_sft_loss(self, model, inputs, num_items_in_batch=None, trainer=None):
        outputs = original(self, model, inputs, num_items_in_batch=None, trainer=trainer)
        if num_items_in_batch is not None and "labels" in inputs:
            labels = inputs["labels"]
            outputs.loss = normalize_loss(outputs.loss, (labels[:, 1:] != -100).sum(), num_items_in_batch)
        return outputs

    Template.compute_sft_loss = compute_sft_loss


install_swift_loss_normalization()
