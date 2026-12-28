"""Materialize one complete temporal patch group at a time before attention."""
from functools import wraps
import torch
from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor
original=Qwen2VLVideoProcessor._preprocess

@wraps(original)
def grouped(self,videos,*a,**kw):
    n=kw.get('temporal_patch_size')
    if len(videos)!=1 or n!=2 or len(videos[0])<=n or str(kw.get('return_tensors')) not in ('pt','TensorType.PYTORCH'):
        return original(self,videos,*a,**kw)
    v=videos[0]
    parts=[]
    grids=[]
    print("Qwen2VL preprocess groups",v.shape,n,flush=True)
    for i in range(0,len(v),n):
        frames=v[i:i+n].contiguous()
        frames.sync()
        r=original(self,[frames],*a,**kw)
        pixels=r['pixel_values_videos']
        pixels.sync()
        parts.append(pixels)
        (grid,)=r['video_grid_thw'].tolist()
        assert grid[0]==1 and (not grids or grids[0]==grid)
        grids.append(grid)
    r['pixel_values_videos']=torch.cat(parts,dim=0).sync()
    r['video_grid_thw']=r['video_grid_thw'].new_tensor([[len(grids),*grids[0][1:]]])
    return r
Qwen2VLVideoProcessor._preprocess=grouped

# Keep allocator observations separate from the backend's own computation.
real_empty = torch.accelerator.empty_cache
def reclaim(*args,**kwargs):
    def mem():
        stats=torch.accelerator.memory_stats()
        return [int(stats.get('allocated_bytes.all.'+k,-1)) for k in ('current','peak')]+[int(torch.accelerator.memory_reserved())]
    before=mem()
    result=real_empty(*args,**kwargs)
    print('allocator [live,peak,reserved]',before,mem(),flush=True)
    return result
torch.accelerator.empty_cache=reclaim

def stage(fn):
    @wraps(fn)
    def apply(self,*args,**kwargs):
        x=args[0] if args else kwargs.get('image')
        if not isinstance(x,torch.Tensor) or x.ndim!=5 or x.shape[1]<2:
            return fn(self,*args,**kwargs)
        ys=[]
        for i in range(x.shape[1]):
            frame=x[:,i:i+1].contiguous().sync()
            y=fn(self,frame,*args[1:],**kwargs) if args else fn(self,**dict(kwargs,image=frame))
            ys.append(y.sync())
        out=torch.cat(ys,dim=1).sync()
        if out.is_cuda:
            print("one-frame stage",fn.__name__,out.shape,torch.cuda.max_memory_allocated(),flush=True)
        return out
    return apply

for name in ('convert_to_rgb','resize','rescale_and_normalize'):
    setattr(Qwen2VLVideoProcessor,name,stage(getattr(Qwen2VLVideoProcessor,name)))
