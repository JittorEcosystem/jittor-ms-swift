from functools import wraps
import numpy as np
import torch
from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

original=MRotaryEmbedding.get_next_input_positions_tensor
@wraps(original)
def write(out,out_offset,mrope_position_delta,context_len,num_new_tokens):
    if isinstance(out,np.ndarray):
        return original(out,out_offset,mrope_position_delta,context_len,num_new_tokens)
    assert isinstance(out,torch.Tensor) and out.dtype==torch.int64 and out.shape[0]==3
    assert 0<=out_offset<=out.shape[1]-num_new_tokens and num_new_tokens>=0
    vals=np.empty((3,num_new_tokens),dtype=np.int64)
    original(vals,0,mrope_position_delta,context_len,num_new_tokens)
    if num_new_tokens:
        out[:,out_offset:out_offset+num_new_tokens].copy_(torch.from_numpy(vals))
MRotaryEmbedding.get_next_input_positions_tensor=staticmethod(write)
