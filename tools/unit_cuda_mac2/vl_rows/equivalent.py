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

def old(name):
    c=next(x for x in tree.body if getattr(x,'name','')==name)
    f=next(x for x in c.body if getattr(x,'name','')=='forward')
    ns=dict(vars(m))
    exec(compile(ast.Module(body=[f],type_ignores=[]),'original.py','exec'),ns)
    return ns['forward']

class MLP:
    forward=m.Qwen2VisionMLP.forward
    def fc1(self,x):return x@self.a,None
    def fc2(self,x):return x@self.b,None
    def act(self,x):return x.relu()

class Attention:
    forward=m.Qwen2VisionAttention.forward
    def qkv(self,x):return torch.cat((x,2*x,3*x),-1),None
    def split_qkv(self,x):return [z.view(*z.shape[:2],2,4) for z in x.chunk(3,-1)]
    def apply_rotary_emb(self,x,c,s):
        self.parts.append(x.shape[1])
        return x*c[None,:,None,:]+torch.cat((-x[...,2:],x[...,:2]),-1)*s[None,:,None,:]
    def attn(self,query,key,value,cu_seqlens,max_seqlen):
        self.seen.append((query,key,value,cu_seqlens,max_seqlen))
        return query+key.mean(dim=1,keepdim=True)+value
    def proj(self,x):return x,None

torch.manual_seed(712)
for n in (8192,8193,65536):
    for dt in [torch.float32,torch.bfloat16]:
        x=torch.randint(-2,3,(n,1,8)).to(dt)
        net=MLP()
        net.a=torch.randint(-2,3,(8,32)).to(dt)
        net.b=torch.randint(-2,3,(32,8)).to(dt)
        assert torch.equal(old('Qwen2VisionMLP')(net,x),net.forward(x))
        z=torch.randn(n,2)
        args=(x,torch.tensor([0,n]),z.cos().repeat(1,2).to(dt),z.sin().repeat(1,2).to(dt),n)
        net=Attention()
        net.parts,net.seen=[],[]
        before=old('Qwen2VisionAttention')(net,*args)
        net.parts=[]
        after=net.forward(*args)
        left,right=net.seen
        assert torch.equal(before,after) and max(net.parts)<=8192 and sum(net.parts)==n
        assert left[-1]==right[-1]==n and all(torch.equal(a,b) for a,b in zip(left[:-1],right[:-1]))
        print('row test',dt,n,net.parts)
print('PASS rows and whole attention inputs')
