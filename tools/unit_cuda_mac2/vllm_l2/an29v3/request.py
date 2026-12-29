import os,sys,ast,hashlib,json
from pathlib import Path
sys.argv.append('--offline')
sys.path.insert(0,str(Path.cwd()))
from worker import model,InferRequest,url,test,cand,torch
from swift.model import get_processor
from swift.template import get_template
from vllm.model_executor.models.qwen2_audio import _get_feat_extract_output_lengths
import numpy as np
assert not torch.cuda.is_available()
src=ast.parse(test.read_text())
fn,=[n for n in src.body if getattr(n,'name',None)=='_infer_audio']
request,=[ast.literal_eval(n) for n in ast.walk(fn) if isinstance(n,ast.Dict) and any(isinstance(v,ast.Constant) and v.value=='user' for v in n.values)]
assert url in [n.value for n in ast.walk(fn) if isinstance(n,ast.Constant)]
p=get_processor(model_id_or_path=model,download_model=True)
tpl=get_template(p)
tpl.set_mode('vllm')
encoded=tpl.encode(InferRequest(messages=[request],audios=[url]))
ids=encoded['input_ids']
text=p.tokenizer.decode(ids,skip_special_tokens=False)
print('prompt',repr(text),flush=True)
print('keys',encoded.keys(),flush=True)
audio,=encoded['audios']
print('audio',type(audio),flush=True)
from vllm.model_executor.models.qwen2_audio import Qwen2AudioMultiModalDataParser
parser=Qwen2AudioMultiModalDataParser(target_sr=p.feature_extractor.sampling_rate,target_channels=1)
assert isinstance(audio,tuple)
raw,sr=audio
print('source',sr,raw.shape,flush=True)
a=np.asarray(parser._parse_audio_data([audio]).get(0))
from swift.template.vision_utils import load_audio
legacy=load_audio(url,16000)
print('resample',len(a),len(legacy),float(abs(a-legacy).max()),flush=True)
assert sr==16000 and np.array_equal(a,legacy) and len(a)==32800
np.save('./'+os.environ['SIDE']+'-actual.npy',a)
assert a.ndim==1 and np.isfinite(a).all()
tok=p.tokenizer.convert_tokens_to_ids('<|AUDIO|>')
assert ids.count(tok)==1
f=p.feature_extractor([a],sampling_rate=16000,return_attention_mask=True,return_tensors='pt')
mask=f['attention_mask']
n=int(_get_feat_extract_output_lengths(mask.sum(-1))[1].item())
assert 0<n<=750
ix=ids.index(tok)
expanded=ids[:ix]+[tok]*n+ids[ix+1:]
def sha(v):return hashlib.sha256(v.tobytes()).hexdigest()
np.save('./'+os.environ['SIDE']+'-actual-features.npy',f['input_features'].float().numpy())
record=dict(source_sr=sr,legacy_sha=sha(legacy),model=model,template=type(tpl).__name__,prompt=text,ids=ids,audio_token=tok,samples=len(a),wave=sha(a),mask=sha(mask.numpy()),frames=int(mask.sum().item()),audio_tokens=n,expanded=len(expanded),expanded_sha=sha(np.asarray(expanded,dtype='<i8')))
print(record)
Path('./'+os.environ['SIDE']+'.json').write_text(json.dumps(record,indent=2))

ref=json.loads(Path('../audio-input29/'+os.environ['SIDE']+'.json').read_text())
for k in ['ids','prompt','samples','audio_token','frames','mask','expanded_sha','audio_tokens']:
    assert record[k]==ref[k],k
assert record['wave']==ref['legacy_sha'] and record['wave']!=ref['wave']
print('PASS direct resample')
