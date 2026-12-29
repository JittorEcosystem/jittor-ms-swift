"""Translate the checkpoint's legacy registration key for Transformers 5."""
from transformers import AutoConfig,AutoImageProcessor
cfg=AutoConfig.from_pretrained('OpenBMB/MiniCPM-Llama3-V-2_5',trust_remote_code=True,local_files_only=True)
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

import hashlib
from pathlib import Path
from tokenizers import Tokenizer
from transformers.tokenization_utils_tokenizers import TokenizersBackend
source=Path('OpenBMB/MiniCPM-Llama3-V-2_5/tokenizer.json').resolve()
assert hashlib.sha256(source.read_bytes()).hexdigest()=='0390823f6a629aecc1bdccdb7db8ef557e43fd0e441ef6805c5d453afa18668b'
convert=TokenizersBackend.convert_to_native_format.__func__
def keep_checkpoint(cls,trust_remote_code=False,**kw):
    path=kw.get('tokenizer_file')
    if cls.__name__=='MiniCPMVTokenizerFast' and path and Path(path).resolve()==source:
        kw.pop('tokenizer_file')
        kw['tokenizer_object']=Tokenizer.from_file(str(source))
        print('using checkpoint BPE',flush=True)
        return kw
    return convert(cls,trust_remote_code=trust_remote_code,**kw)
TokenizersBackend.convert_to_native_format=classmethod(keep_checkpoint)
