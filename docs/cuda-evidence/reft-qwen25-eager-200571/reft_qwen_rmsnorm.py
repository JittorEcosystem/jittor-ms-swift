"""Honor Qwen2RMSNorm's explicit FP32 arithmetic under CUDA autocast."""

from functools import wraps

import jittor as jt
import torch
from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm
from reft_cuda_rowmean import mean_last_dim
from reft_cuda_rsqrt import inverse_root


_original_forward = Qwen2RMSNorm.forward


@wraps(_original_forward)
def _forward(self, hidden_states):
    if not hidden_states.is_cuda:
        return _original_forward(self, hidden_states)
    # The model itself widens, normalizes in FP32, then restores the input
    # dtype before applying its affine weight. Keep the global AMP register
    # from narrowing the explicitly widened intermediate operations.
    with torch.autocast(device_type="cuda", enabled=False), jt.flag_scope(amp_reg=0):
        value = hidden_states.float()
        variance = mean_last_dim(value.pow(2))
        normalized = (value * inverse_root(variance + self.variance_epsilon)).to(hidden_states.dtype)
        return self.weight * normalized


Qwen2RMSNorm.forward = _forward
