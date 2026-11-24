"""Keep the CUDA BF16 gradient join for Qwen2's shared Q/K/V input ordered."""

from functools import wraps

from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention

from reft_loreft_grad_order import split_inputs


_original = Qwen2Attention.forward


def _use_input(value):
    def hook(_module, args):
        return (value, *args[1:])

    return hook


@wraps(_original)
def _forward(self, hidden_states, *args, **kwargs):
    if not hidden_states.is_cuda or not hidden_states.requires_grad:
        return _original(self, hidden_states, *args, **kwargs)
    values = split_inputs(hidden_states)
    handles = []
    try:
        for projection, value in zip((self.v_proj, self.k_proj, self.q_proj), values):
            handles.append(projection.register_forward_pre_hook(_use_input(value)))
        return _original(self, hidden_states, *args, **kwargs)
    finally:
        for handle in handles:
            handle.remove()


Qwen2Attention.forward = _forward
