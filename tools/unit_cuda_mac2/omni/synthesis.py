import numpy as np
from cephes import window
from frequency import frequencies
from mkl import pos
def generate(cfg):
 t=cfg['thinker_config']
 data={}
 for block,c in [('thinker',t['text_config']),('talker',cfg['talker_config'])]:
  dim=c.get('head_dim') or c['hidden_size']//c['num_attention_heads']
  assert c['rope_theta']==1000000 and dim==128
  value=frequencies(c['rope_theta'],dim)
  for i in range(c['num_hidden_layers']):
   data[f'{block}.model.layers.{i}.self_attn.rotary_emb.inv_freq']=value
  data[f'{block}.model.rotary_emb.inv_freq']=value
 assert len(data)==54
 a=t['audio_config']
 assert a['d_model']==1280 and a['max_source_positions']==1500
 data['thinker.audio_tower.positional_embedding.positional_embedding']=pos(2)
 filt=window().reshape(1,1,12)
 prefix='token2wav.code2wav_bigvgan_model.'
 for direction in ['upsample','downsample']:
  data[prefix+'activation_post.'+direction+'.filter']=filt
  for i in range(18):
   for j in range(6):
    data[prefix+f'resblocks.{i}.activations.{j}.{direction}.filter']=filt
 return data
