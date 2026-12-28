import os,json,hashlib,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
def read(p):return json.loads(p.read_bytes())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
base=Path(os.environ['BASE'])
proof=read(base/'evidence.json')
q=Path(os.environ['Q'])
a=Path(os.environ['A'])/'evidence'
m=Path(os.environ['MODEL'])
ref=a/'qwen3-4b-official/signature-preserved-257281-0'
for rel,h in proof['sha256'].items():
 assert sha(q/rel)==h,rel
print('manifest',len(proof['sha256']))
assert sha(ref/'native/original-junit.xml')==proof['native']['junit_sha256']
assert sha(Path(os.environ['ROOT'])/'sources/swift-git-ff512877/tests/test_align/test_template/test_llm.py')==proof['test_sha256']
v=[]
for name in ['native','candidate','candidate-control']:
 d=q/'278082'/name
 z=read(d/'full-trajectory-result.json')
 assert z['exitstatus']==0 and z['GPU_count']==1 and len(z['reports'])==3
 assert all(r['node_id']==proof['node_id'] and r['outcome']=='passed' and not r['wasxfail'] for r in z['reports'])
 case,=ET.parse((ref/'native' if name=='native' else d)/'original-junit.xml').iter('testcase')
 assert case.get('name')=='test_qwen3' and not len(case)
 if name!='native':assert z['fallback_after']==0
 v.append(z)
n,c,u=v
assert n['state'][0]['parameters']==c['state'][0]['parameters'] and len(n['state'][0]['parameters'])==399
x,y=[t['state'][0]['buffers'][0] for t in (n,c)]
assert [i for i,(p,r) in enumerate(zip(x['values'],y['values'])) if p!=r]==[37]
count=0
for j,(i,o,h) in enumerate(zip(*(z['requests'] for z in v))):
 assert i['generated_sequence']==o['generated_sequence']==h['generated_sequence']
 assert len(i['forwards'])==len(o['forwards'])==[10,67,10,67][j]
 for l,r in zip(i['forwards'],o['forwards']):
  assert all(l[k]==r[k] for k in ['actual_input_contract','logit_BF16_SHA256','prefix_ids_SHA256','prefix_tokens'])
  data=np.load(ref/'native-frozen-full-reference'/l['reference_file'],allow_pickle=False)
  assert data.size==151936 and hashlib.sha256(data.tobytes()).hexdigest()==l['logit_BF16_SHA256']
  count+=1
assert count==154
print('vectors',count,'exact')
files=read(a/'qwen3-signature-preserved-contract-20261212.json')['offline_verified_assets']
for rec in files:
 p=m/rec['path']
 assert sha(p)==rec['sha256'],p.name
print('assets',len(files))
