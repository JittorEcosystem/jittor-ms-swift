import json,sys,hashlib,os
import numpy as np
from pathlib import Path
from xml.etree import ElementTree as ET
def read(p):return json.loads(p.read_bytes())
def check(d):
 case,=ET.parse(d/'junit.xml').iter('testcase')
 r=read(d/'receipt.json')
 assert case.get('name')==r['node'].split('::')[1] and not any(case.find(k)!=None for k in ('error','failure','skipped'))
 assert (d/'exit').read_text().strip()=='0' and '4090' in r['device'] and r['transformers']=='4.56.2'
 c,=r['calls']
 scores=np.load(d/'logits-0.npy',allow_pickle=False)
 assert list(scores.shape)==c['shape'] and c['shape'][0]==len(c['tokens'])==len(c['prefixes'])
 assert np.isfinite(scores).all() and hashlib.sha256(scores.tobytes()).hexdigest()==c['sha']
 return r,c,scores,read(d/'state.json')
a,b=map(Path,sys.argv[1:])
r,m,p,x=check(a)
s,n,q,y=check(b)
assert r['node']==s['node'] and s['fallback']==0
diff=[k for k in sorted(x.keys()|y.keys()) if x.get(k)!=y.get(k)]
prefix=0
for i,(u,v) in enumerate(zip(m['prefixes'],n['prefixes'])):
 if u!=v or m['tokens'][:i]!=n['tokens'][:i]:break
 prefix+=1
print('states',len(x),len(y),len(diff),diff[:6],flush=True)
print('native/candidate',p.shape,q.shape,'matched prefix',prefix,'mismatch',[k for k in ('text','inputs','tokens','prefixes','sha') if m[k]!=n[k]],flush=True)
assert prefix>0 and p.shape[1]==q.shape[1]
a1,b1=p[:prefix],q[:prefix]
delta=np.abs(a1-b1)
bad=delta>0.01+0.01*np.abs(a1)
z=dict(node=s['node'],native=str(a),candidate=str(b),state_entries=len(x),state_diff=diff,matched_prefix=prefix,compared=a1.size,over=int(bad.sum()),max_abs=float(delta.max()),first_bad=next((i for i,v in enumerate(bad) if v.any()),None),native_sha=m['sha'],candidate_sha=n['sha'],same_tokens=m['tokens']==n['tokens'],same_text=m['text']==n['text'],same_inputs=m['inputs']==n['inputs'])
print(z['max_abs'],z['over'],z['first_bad'])
z['complete']=not diff and not z['over'] and z['same_inputs'] and z['same_tokens'] and z['same_text'] and len(p)==len(q)==prefix
Path(str(b)+'-paired.json').write_text(json.dumps(z,indent=2))
assert z['complete']
