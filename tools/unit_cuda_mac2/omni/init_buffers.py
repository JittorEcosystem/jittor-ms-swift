"""Scoped constructors for the pinned Qwen2.5-Omni candidate process."""
import functools,os
from check_buffers import generated
import torch
from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as omni

def install():
    assert os.environ['SIDE']=='candidate'
    values=dict(generated())
    assert len(values)==273
    frequency=values['thinker.model.rotary_emb.inv_freq']
    audio=values['thinker.audio_tower.positional_embedding.positional_embedding']
    kernel=values['token2wav.code2wav_bigvgan_model.activation_post.upsample.filter']
    rotary=omni.Qwen2_5OmniRotaryEmbedding
    init=rotary.__init__
    @functools.wraps(init)
    def rope(self,config,device=None):
        init(self,config,device)
        assert self.rope_type=='default' and config.rope_theta==1000000 and tuple(self.inv_freq.shape)==(64,)
        self.inv_freq=torch.from_numpy(frequency.copy()).to(device=self.inv_freq.device)
        self.original_inv_freq=self.inv_freq
    def position(self,length,channels,max_timescale=10000):
        assert (length,channels,max_timescale)==(1500,1280,10000)
        torch.nn.Module.__init__(self)
        self.register_buffer('positional_embedding',torch.from_numpy(audio.copy()),persistent=False)
    def kaiser(cutoff,half_width,kernel_size):
        assert (cutoff,half_width,kernel_size)==(.25,.3,12)
        return torch.from_numpy(kernel.copy())
    rotary.__init__=rope
    omni.SinusoidsPositionEmbedding.__init__=position
    omni.kaiser_sinc_filter1d=kaiser
