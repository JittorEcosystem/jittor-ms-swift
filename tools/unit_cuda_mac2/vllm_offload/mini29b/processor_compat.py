import os
if os.environ['SIDE']=='candidate':
    import torch
    from flash_attn import bert_padding, flash_attn_func, flash_attn_varlen_func
    if not hasattr(bert_padding,'index_first_axis'):
        def index_first_axis(x, indices):
            return torch.index_select(x, 0, indices)
        bert_padding.index_first_axis=index_first_axis
    from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input

"""Translate the checkpoint's legacy registration key for Transformers 5."""
from transformers import AutoConfig,AutoImageProcessor
cfg=AutoConfig.from_pretrained('OpenBMB/MiniCPM-V-2_6',trust_remote_code=True,local_files_only=True)
register=AutoImageProcessor.register
def compatible(key,*a,**kw):
    if key=='MiniCPMVImageProcessor':
        (image_type,)=a
        assert image_type.__name__==key
        assert type(cfg).__name__=='MiniCPMVConfig'
        return register(type(cfg),image_processor_classes={'pil':image_type},exist_ok=True)
    return register(key,*a,**kw)
AutoImageProcessor.register=staticmethod(compatible)

import os
if os.environ['SIDE']=='candidate':
    from torch.nn import functional as F
    batch_unfold=F.unfold
    def unfold(input,kernel_size,dilation=1,padding=0,stride=1):
        if input.ndim==3:
            return batch_unfold(input.unsqueeze(0),kernel_size,dilation,padding,stride).squeeze(0)
        return batch_unfold(input,kernel_size,dilation,padding,stride)
    F.unfold=unfold
