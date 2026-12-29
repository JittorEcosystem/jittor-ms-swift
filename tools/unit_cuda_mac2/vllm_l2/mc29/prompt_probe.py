import sys
sys.argv.append('--offline')
from worker import model,url,InferRequest
from swift.model import get_processor
from swift.template import get_template
processor=get_processor(model_id_or_path=model,download_model=False)
tok=processor.tokenizer
tpl=get_template(processor)
tpl.set_mode('vllm')
r=InferRequest(messages=[dict(role='user',content='describe the image.')],images=[url])
encoded=tpl.encode(r)
ids=encoded['input_ids']
print('encoded',ids,repr(tok.decode(ids)),tpl.template_meta.stop_words)
print('special',[(a,tok.convert_tokens_to_ids(a),tok.encode(a,add_special_tokens=False)) for a in ['<|eot_id|>','<|end_of_text|>','<|begin_of_text|>','<image>','</image>','<unk>']])
print('template',repr(tok.apply_chat_template([dict(role='user',content='<image>./</image>describe the image.')],add_generation_prompt=True,tokenize=False)))
from tokenizers import Tokenizer
import processor_compat
from vllm.tokenizers import get_tokenizer
ref=Tokenizer.from_file(str(processor_compat.source))
vt=get_tokenizer(model,trust_remote_code=True)
for obj in [tok,vt]:
    for text in ['user','assistant','describe the image.','\n\n','<image>./</image>',tok.decode(ids)]:
        assert obj.encode(text,add_special_tokens=False)==ref.encode(text,add_special_tokens=False).ids,text
    assert ref.decode(ids,skip_special_tokens=False)==obj.decode(ids)
assert ref.encode(tok.decode(ids),add_special_tokens=False).ids==ids
assert len(ids)==19
print('PASS BPE',len(ids))
