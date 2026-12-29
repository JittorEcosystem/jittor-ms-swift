import numpy as np
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec,compute_layout_strides,compute_layer_kv_cache_shape_bytes,KVCacheLayout,KVCacheTensor,create_kv_cache_views
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
layouts=TritonAttentionBackend.supported_kv_cache_layouts()
assert layouts is None or KVCacheLayout.LBHNC in layouts
spec=FullAttentionSpec(block_size=16,num_kv_heads=2,head_size=128,dtype=torch.bfloat16)
shape=(3,*compute_layer_kv_cache_shape_bytes(spec,5))
assert shape==(3,5,2,16,512)
base=np.arange(np.prod(shape)//2,dtype=np.int64).reshape(3,5,2,16,256)%127
for layout in (KVCacheLayout.LBHNC,KVCacheLayout.LBNHC):
    strides=compute_layout_strides(spec,5,3,layout)
    data=base if layout==KVCacheLayout.LBHNC else base.transpose(0,1,3,2,4)
    buf=torch.tensor(data.copy().reshape(-1),dtype=torch.bfloat16).view(torch.int8)
    spec_tensor=KVCacheTensor(size=int(np.prod(shape)),layers=['a','b','c'],layer_stride=strides[0],block_stride=strides[1])
    views=create_kv_cache_views(buf,spec,5,layout,spec_tensor)
    for i,v in enumerate(views):
        match=np.array_equal(v.float().numpy(),base[i])
        print('KV match',layout,i,match,v.is_contiguous())
        if layout==KVCacheLayout.LBHNC:assert match and v.is_contiguous()
