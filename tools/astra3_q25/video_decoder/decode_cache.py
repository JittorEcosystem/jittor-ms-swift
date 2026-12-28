"""Read logical K/V for video attention after its normal decode update, without writing it."""
from pathlib import Path


def gather(cache, table, n):
    import torch
    if cache.ndim!=4 or cache.shape[1]!=2 or cache.shape[3]!=256 or cache.dtype!=torch.bfloat16:
        raise ValueError(f'Unexpected cache geometry {cache.shape}, {cache.dtype}')
    width=int(cache.shape[2])
    blocks=(n+width-1)//width
    index=table[0,:blocks].contiguous()
    selected=torch.index_select(cache,0,index.long()).transpose(1,2).contiguous()
    logical=selected.reshape(-1,2,256)[:n]
    return tuple(x.contiguous().reshape(n,256) for x in logical.split(128,dim=-1))

def install_cache(block):
    import torch
    from jittor_vllm import triton_attn as backend
    impl=block.self_attn.attn.impl
    original=impl.forward
    op=load_split()
    def observed(layer,query,key,value,kv_cache,attn_metadata,output,output_scale=None,output_block_scale=None):
        result=original(layer,query,key,value,kv_cache,attn_metadata,output=output,output_scale=output_scale,output_block_scale=output_block_scale)
        torch.cuda.synchronize()
        entry=backend._MIRRORS.get(id(kv_cache))
        mirror=entry is not None and entry[0] is kv_cache
        active=entry[1] if mirror else kv_cache
        table=attn_metadata.block_table
        n=int(attn_metadata.seq_lens.cpu().numpy().reshape(-1)[0])
        if (not 2717<=n<=2779 or attn_metadata.num_actual_tokens!=1 or not active.is_cuda
                or output_scale is not None or output_block_scale is not None
                or layer is not block.self_attn.attn):
            raise ValueError("Unexpected video decode metadata")
        kv=gather(active,table,n)
        if tuple(query.shape)!=(1,16,128) or query.dtype!=torch.bfloat16 or result is not output or tuple(output.shape)!=tuple(query.shape):
            raise ValueError('Unexpected query shape or dtype')
        y=torch.empty_like(query.contiguous())
        workspace=torch.empty((1<<18,),device=query.device,dtype=torch.float32)
        buffers=[query.contiguous(),*kv,y,workspace]
        if not all(t.is_cuda and t.device==query.device for t in buffers):
            raise ValueError('Inconsistent decode placement')
        pointers=[t.data_ptr() for t in buffers]
        torch.cuda.synchronize()
        status=op(*pointers,n,22)
        if status:raise RuntimeError(f'Decode attention status {status}')
        torch.cuda.synchronize()
        output.swap(y)
        return output
    impl.forward=observed


def load_split():
    import ctypes as c
    op=c.CDLL(str(Path(__file__).with_name("split.so"))).decode
    op.argtypes=[c.c_void_p]*5+[c.c_int]*2
    op.restype=c.c_int
    return op
