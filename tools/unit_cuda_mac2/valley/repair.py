import functools
import os

def cast_attention(attention):
    import torch
    params = dict(attention.named_parameters())
    assert set(params) == {'in_proj_weight', 'in_proj_bias', 'out_proj.weight', 'out_proj.bias'}
    attention.to(dtype=torch.bfloat16)
    assert all(p.dtype == torch.bfloat16 for p in attention.parameters())

def install():
    assert os.environ['SIDE'] == 'candidate'
    import frequency, torch
    from swift.model.models.valley import ValleyLoader
    frequency.install()
    original = ValleyLoader.get_model
    @functools.wraps(original)
    def load(self, *args, **kwargs):
        model = original(self, *args, **kwargs)
        assert model.dtype == torch.bfloat16
        cast_attention(model.model.vision_tower.vision_tower.vision_model.head.attention)
        return model
    ValleyLoader.get_model = load
