import os,numpy as np,json,hashlib
from pathlib import Path
ref=Path(os.environ['A'])/'evidence/qwen3-4b-official/signature-preserved-257281-0/native-frozen-full-reference'
u,v=[json.loads((Path(os.environ['Q'])/'278082'/s/'full-trajectory-result.json').read_bytes()) for s in ('native','candidate')]
for z in u,v:
 assert len(z['state'])==len(z['state'][0]['buffers'])==1
 assert len(z['requests'])==4
a,b=(z['state'][0]['buffers'][0] for z in (u,v))
assert all(a[k]==b[k] for k in ['name','device','shape','dtype'])
print(a['name'],a['device'],a['shape'],a['dtype'],abs(a['values'][37]-b['values'][37]))
count=0
for r in u['requests']:
 for l in r['forwards']:
  data=np.load(ref/l['reference_file'],allow_pickle=False)
  assert data.itemsize==2 and hashlib.sha256(data.tobytes()).hexdigest()==l['logit_BF16_SHA256']
  assert not np.any((data.view(np.uint16)&0x7f80)==0x7f80)
  count+=data.size
assert count==23398144
print('finite',count)
