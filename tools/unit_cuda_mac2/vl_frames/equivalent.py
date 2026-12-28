"""Isolate frame boundaries, rotary lookup, attention, and spatial grouping."""
import ast,hashlib,os,sys
from pathlib import Path
import torch
from vllm.model_executor.models import qwen2_vl as m
assert hashlib.sha256(Path('original.py').read_bytes()).hexdigest()=='ccb2f276638582d6a117a0a522dbaf69cba8a21ddf2950ca02221f4367c64338'
tree=ast.parse(Path('original.py').read_bytes())
cls=next(x for x in tree.body if getattr(x,'name','')=='Qwen2VisionTransformer')
func=next(x for x in cls.body if getattr(x,'name','')=='forward')
env=dict(vars(m))
exec(compile(ast.Module(body=[func],type_ignores=[]),'original.py','exec'),env)
ref=env['forward']
class Position:
    def get_cos_sin(self,size):
        x=torch.arange(size,dtype=torch.float32).reshape(-1,1)*torch.tensor([1.,.01])
        return x.cos(),x.sin()
class Trace:
    device=torch.device('cpu')
    dtype=torch.float32
    spatial_merge_size=2
    attn_backend=m.AttentionBackendEnum.FLASH_ATTN
    rotary_pos_emb=Position()
    forward=m.Qwen2VisionTransformer.forward
    prepare_encoder_metadata=m.Qwen2VisionTransformer.prepare_encoder_metadata
    rot_pos_emb=m.Qwen2VisionTransformer.rot_pos_emb
    compute_attn_mask_seqlen=m.Qwen2VisionTransformer.compute_attn_mask_seqlen
    def __init__(self):
        self.blocks=[self.block]
        self.frames=[]
        self.calls=[]
    def patch_embed(self,x):
        self.calls.append(len(x))
        return x
    def block(self,x,cu_seqlens,rotary_pos_emb_cos,rotary_pos_emb_sin,max_seqlen):
        lengths=cu_seqlens.diff().tolist()
        assert max(lengths)==int(max_seqlen)
        self.frames.extend(lengths)
        q=x[:,0]*rotary_pos_emb_cos+rotary_pos_emb_sin
        out=[]
        for chunk in q.split(lengths):
            if len(chunk)<=128:
                out.append(torch.nn.functional.scaled_dot_product_attention(chunk,chunk,chunk))
            else:
                out.append(chunk+chunk.mean(0))
        return torch.cat(out)
    def merger(self,x):return x.reshape(-1,16)
torch.manual_seed(567)
for grid in [[[1,54,54]],[[2,256,256]],[[3,128,128],[1,54,54]],[[300,8,16]],[[1,256,256]],[[2,128,128]]]:
    n=sum(t*h*w for t,h,w in grid)
    a,b=Trace(),Trace()
    x=torch.randn(n,4)
    y=ref(a,x,torch.tensor(grid))
    z=b.forward(x,torch.tensor(grid))
    assert torch.equal(y,z) and a.frames==b.frames
    assert sum(b.calls)==n
    if n>32768 and any(t>1 for t,h,w in grid):assert len(b.calls)>1
    else:assert b.calls==[n]
    print('checked',grid,b.calls,hashlib.sha256(z.numpy().tobytes()).hexdigest()[:14])
print('PASS temporal partition')
