"""Isolated MiniCPM vision text RoPE, Transformers 4.51.3."""
from rope_sleef import frequencies


def install(model_type):
    import torch
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    if model_type not in ('minicpmv', 'minicpmo'):
        raise ValueError(model_type)

    def init(config, device=None, seq_len=None, **kwargs):
        assert not kwargs and config.model_type == model_type and not config.rope_scaling
        assert getattr(config, 'partial_rotary_factor', 1.0) == 1.0
        values = frequencies(config.rope_theta, config.hidden_size // config.num_attention_heads)
        return torch.tensor(values, dtype=torch.float32, device=device), 1.0

    ROPE_INIT_FUNCTIONS['default'] = init
