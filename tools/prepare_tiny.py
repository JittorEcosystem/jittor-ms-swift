"""Create fixed offline Llama/tokenizer/data inputs with native PyTorch only."""
import argparse
import json
import os
from pathlib import Path
from benchmark import external_new

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    output=external_new(a.output)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MODELSCOPE_OFFLINE='1')
    from runtime_context import runtime
    with runtime('torch','cpu','ms-swift','4.5.2') as (torch,_,identity):
        from transformers import LlamaConfig,LlamaForCausalLM,PreTrainedTokenizerFast
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        torch.manual_seed(7)
        config=LlamaConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,
                           num_key_value_heads=2,max_position_embeddings=256,tie_word_embeddings=False,attention_dropout=0.)
        model=LlamaForCausalLM(config);model.save_pretrained(output/'model')
        vocab={'<unk>':0,'<s>':1,'</s>':2,'<pad>':3};vocab.update({'word'+str(i):i+4 for i in range(60)})
        backend=Tokenizer(WordLevel(vocab,unk_token='<unk>'));backend.pre_tokenizer=Whitespace()
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='<unk>',bos_token='<s>',eos_token='</s>',pad_token='<pad>')
        tokenizer.save_pretrained(output/'model')
        with (output/'train.jsonl').open('w') as handle:
            for i in range(8):handle.write(json.dumps({'messages':[{'role':'user','content':'word%d word%d'%(i,i+1)}, {'role':'assistant','content':'word%d word%d'%(i+2,i+3)}]})+'\n')
    (output/'preparation.json').write_text(json.dumps(identity,indent=2)+'\n')
    print('Prepared fixed local model and messages at',output)
if __name__=='__main__':main()
