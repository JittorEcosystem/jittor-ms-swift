"""Bound scratch space for the frozen, mask-free Hunyuan vision encoder."""
from transformers.models.hunyuan_vl import modeling_hunyuan_vl as upstream
import torch

original_attention = upstream.eager_attention_forward
original_block = upstream.HunYuanVisionBlock.forward


def chunk_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    if not (
        isinstance(module, upstream.HunYuanVisionAttention)
        and not torch.is_grad_enabled()
        and not any(p.requires_grad for p in module.parameters())
        and attention_mask is None
        and dropout == 0
        and not kwargs.get("output_attentions", False)
    ):
        return original_attention(module, query, key, value, attention_mask, scaling, dropout, **kwargs)

    outputs = []
    for offset in range(0, query.shape[-2], 256):
        block, weights = original_attention(
            module, query[..., offset:offset + 256, :], key, value, None, scaling, 0, **kwargs
        )
        block.sync()
        del weights
        outputs.append(block)
    return torch.cat(outputs, dim=1), None


def frozen_block(self, hidden_states, *args, **kwargs):
    if hidden_states.requires_grad or any(p.requires_grad for p in self.parameters()):
        return original_block(self, hidden_states, *args, **kwargs)
    import jittor as jt

    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        output = original_block(self, hidden_states, *args, **kwargs)
        output.sync()
        return output


def install():
    upstream.eager_attention_forward = chunk_attention
    upstream.HunYuanVisionBlock.forward = frozen_block
