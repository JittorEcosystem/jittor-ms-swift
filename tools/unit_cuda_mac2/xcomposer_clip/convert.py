"""Byte-exact conversion of the official vision checkpoint. No model inference."""
from pathlib import Path
import torch,hashlib,json
from safetensors.torch import save_file,load_file
import sys
path=Path(sys.argv[1])
def digest(f):
 with f.open('rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
assert digest(path)=='f2345623c2fe3bd46d9251d7dfdbfc8d55cea5411a1e42940ee15cde730d45c4'
raw=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
dest=Path('model.safetensors')
if not dest.exists():save_file(raw,str(dest),metadata={'format':'pt'})
restored=load_file(str(dest))
assert restored.keys()==raw.keys()
audit={}
for k,t in raw.items():
 v=restored[k]
 assert v.dtype==t.dtype and v.shape==t.shape and torch.equal(t.view(torch.uint8),v.view(torch.uint8))
 audit[k]=[str(t.dtype),list(t.shape),int(torch.isinf(t).sum()),int(torch.isnan(t).sum()),hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()]
 if any(audit[k][2:4]):print(k,audit[k][:4])
Path('audit.json').write_text(json.dumps(audit))
print('all raw bytes identical',len(audit),digest(dest))
