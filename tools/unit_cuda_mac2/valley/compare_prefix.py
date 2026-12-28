import json,sys,hashlib
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
def read(p):return json.loads(p.read_bytes())
def validate(d):
 case,=ET.parse(d/'junit.xml').iter('testcase')
 assert case.get('name')=='test_valley' and all(case.find(k) is None for k in ['error','failure','skipped'])
 assert (d/'exit').read_text().strip()=='0'
 r=read(d/'receipt.json')
 assert '4090' in r['device'] and r.get('fallback',0)==0 and len(r['calls'])==2
 for k,x in enumerate(r['calls']):
  v=np.load(d/f'logits-{k}.npy',allow_pickle=False)
  assert list(v.shape)==x['shape'] and len(x['prefixes'])==len(x['tokens'])==v.shape[0]
  assert hashlib.sha256(v.tobytes()).hexdigest()==x['sha'] and np.isfinite(v).all()
 assert {'images','pixel_values','image_grid_thw','image_sizes'} <= set(r['calls'][1]['inputs'])
 return r
a,b=map(Path,sys.argv[1:])
r,s=validate(a),validate(b)
assert s['fallback']==0 and r['node']==s['node'] and r['transformers']==s['transformers']=='4.55.2'
x,y=read(a/'state.json'),read(b/'state.json')
diff=[k for k in sorted(x.keys()|y.keys()) if x.get(k)!=y.get(k)]
print('state',len(x),len(y),'differences',len(diff),diff[:10])
for i,(m,n) in enumerate(zip(r['calls'],s['calls'])):
 print(i,m['shape'],n['shape'],[k for k in ['tokens','text','sha','inputs','prefixes'] if m[k]!=n[k]])
 p,q=(np.load(d/f'logits-{i}.npy',allow_pickle=False) for d in (a,b))
 # Include the row predicting the first divergent token. Later rows have different histories.
 if m['inputs']!=n['inputs']:
  print('input mismatch',i,[key for key in m['inputs'].keys()|n['inputs'].keys() if m['inputs'].get(key)!=n['inputs'].get(key)])
  continue
 common = 0
 for j, (u,v) in enumerate(zip(m['prefixes'],n['prefixes'])):
  if u != v:
   break
  common += 1
  if m['tokens'][j] != n['tokens'][j]:
   print('divergence at', j+1, m['tokens'][j], n['tokens'][j])
   for row in (p[j],q[j]):
    idx = np.argsort(-row,kind='stable')[:3]
    print('top3', idx, row[idx])
   break
 if common and p.shape[1:]==q.shape[1:]:
  print('matching input steps', common)
  p,q=p[:common],q[:common]
  z=np.abs(p-q)
  print('different',np.count_nonzero(z),'max',z.max(),'first row',np.flatnonzero(z.any(axis=1))[:1])
assert not diff and all(m[k]==n[k] for m,n in zip(r['calls'],s['calls']) for k in ['tokens','text','sha','inputs','prefixes'])
print('EXACT')
