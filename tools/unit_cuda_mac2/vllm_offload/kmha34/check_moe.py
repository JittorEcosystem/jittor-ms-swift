import inspect,json
from pathlib import Path
from vllm.model_executor.offloader.uva import UVAOffloader
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
def verify(extra,model):
    assert 'self.routed_experts = routed_experts' in inspect.getsource(MoERunner.__init__)
    assert 'f".{param}." in f".{prefix}{name}."' in inspect.getsource(UVAOffloader)
    sizes=[]
    cfg=json.loads((Path(model)/'config.json').read_bytes())['text_config']
    n=cfg['num_hidden_layers']-cfg['first_k_dense_replace']
    for key,k in [('w13_weight',2),('w2_weight',1)]:
        assert f'register_parameter("{key}"' in inspect.getsource(UnquantizedFusedMoEMethod)
        full=f'.mlp.experts.routed_experts.{key}.'
        assert f'.experts.{key}.' not in full
        assert any(f'.{param}.' in full for param in extra['cpu_offload_params'])
        sizes.append(2*k*cfg['hidden_size']*cfg['n_routed_experts']*cfg['moe_intermediate_size'])
    print('matched expert tensors',sizes,n,sum(sizes)*n/2**30)
    assert n==26 and sizes==[704<<20,352<<20] and sum(sizes)*n>extra['cpu_offload_gb']*2**30
    from vllm import envs
    from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import grouped_topk
    import numpy as np
    import torch
    assert not envs.VLLM_USE_FUSED_MOE_GROUPED_TOPK
    assert cfg['n_group']==cfg['topk_group']==1 and cfg['num_experts_per_tok']==6
    rng=np.random.default_rng(29)
    x=rng.standard_normal((11,64)).astype('float32')
    bias=rng.uniform(-.15,.15,64).astype('float32')
    scores=1/(1+np.exp(-x))
    ids=np.argsort(-(scores+bias),axis=-1)[:,:6]
    vals=np.take_along_axis(scores,ids,axis=1)
    vals=vals/vals.sum(axis=1,keepdims=True)*cfg['routed_scaling_factor']
    w,i=grouped_topk(torch.zeros(11,2048),torch.tensor(x),6,True,1,1,'sigmoid',cfg['routed_scaling_factor'],torch.tensor(bias))
    ix=i.numpy()
    assert np.array_equal(np.sort(ix,axis=-1),np.sort(ids,axis=-1))
    diff=np.abs(np.take_along_axis(w.numpy(),np.argsort(ix),axis=1)-np.take_along_axis(vals,np.argsort(ids),axis=1))
    assert diff.max()<1e-6
    print('PASS grouped_topk',ix.shape,float(diff.max()))
    from vllm.config.model import ModelConfig
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2Attention,DeepseekV2DecoderLayer
    assert envs.VLLM_MLA_DISABLE and not ModelConfig.use_mla.fget(None)
    assert "attn_cls = DeepseekV2Attention" in inspect.getsource(DeepseekV2DecoderLayer.__init__)
    h=cfg['qk_nope_head_dim']+cfg['qk_rope_head_dim']
    assert h==192 and TritonAttentionBackend.supports_head_size(h)
    size=2*2*h*cfg['num_attention_heads']*cfg['num_hidden_layers']*4096
    assert size==1296*2**20
    print("PASS non-MLA KV MiB",size//2**20)
    import layout
