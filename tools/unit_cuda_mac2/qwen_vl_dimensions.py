"""Validate all Qwen-VL FFN widths from the original metadata, before CUDA allocation."""
import json
from pathlib import Path
import torch
root=Path('Qwen-VL-Chat')
config=json.loads((root/'config.json').read_text())
assert config['architectures']==['QWenLMHeadModel'] and config['visual']
assert (config['intermediate_size'],config['hidden_size'],config['num_hidden_layers'])==(22016,4096,32)
idx=json.loads((root/'pytorch_model.bin.index.json').read_text())['weight_map']
dims={}
for shard in sorted(set(idx.values())):
    weights=torch.load(root/shard,weights_only=True,map_location='meta',mmap=True)
    for name,x in weights.items():
        assert idx[name]==shard
        if name.startswith('transformer.h.') and '.mlp.' in name:
            assert x.dtype==torch.bfloat16
            dims[name]=list(x.shape)
expected={f'transformer.h.{i}.mlp.{k}.weight':([4096,11008] if k=='c_proj' else [11008,4096])
          for i in range(32) for k in ['w1','w2','c_proj']}
assert dims==expected
Path('ffn.json').write_text(json.dumps(dims,sort_keys=True,indent=2))
print(len(dims), 'projections agree, redundant bytes',32*3*4096*11008*2)
