from pathlib import Path
import hashlib,os,numpy as np,json
import torch
def generated():
 p=Path(__file__).parent/'generated.npz'
 with np.load(p,allow_pickle=False) as data:
  assert len(data.files)==273
  for name in data.files:
   v=data[name]
   assert np.isfinite(v).all() and v.dtype==np.float32
   yield name,v
if __name__=='__main__':
 assert not os.environ['CUDA_VISIBLE_DEVICES']
 ref={r['name']:r for r in json.loads((Path(os.environ['REF'])/'parameters-engine-0.json').read_text())['buffers']}
 names=[]
 for k,v in generated():
  r=ref[k]
  x=torch.from_numpy(v.copy())
  assert str(x.dtype).endswith(r['dtype']) and list(x.shape)==r['shape']
  assert hashlib.sha256(x.numpy().tobytes()).hexdigest()==r['value_SHA256']
  names.append(k)
 print(len(names),'candidate input hashes verified',set(ref)-set(names))
