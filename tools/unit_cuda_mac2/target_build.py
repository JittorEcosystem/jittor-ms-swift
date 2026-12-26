"""Build extensions against the compute node's real generated headers and binaries."""
import os,json,hashlib
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
import jittor,torch
from jittor.compat.shim.cpp_extension import cfg
from jittor.compat.shim.backends.flash_attention import official_build
c=cfg()
ext=Path(os.environ['JITTOR_TORCH_EXTENSIONS_DIR'])
def target(p):return 'Linux-6.1.188-xcc/arch4dd62c4bba/' in str(p)
headers=set()
for f in ext.rglob('flash_api_*.o.obj.*.json'):
 for opt in json.loads(f.read_text())['cmd']:
  if opt.startswith('-I') and target(opt):headers.add(Path(opt[2:]))
assert len(headers)==2,headers
cores={}
for key,path in c['cores'].items():
 found=[d/Path(path).name for d in headers if (d/Path(path).name).is_file()]
 assert len(found)==1 and Path(os.environ['JITTOR_HOME']).resolve() in found[0].resolve().parents
 cores[key]=str(found[0])
c.update(cores=cores,core_dirs=sorted(map(str,headers)),cache_path=str(Path(cores['jittor_core']).parent))
print('target',cores)
root=Path(os.environ['JITTOR_FLASH_ATTN_JITTOR_SRC'])
assert official_build._load_official_flash_attention(root) is not None
so=list(ext.rglob('flash_attn_2_cuda_jittor*.so'))
assert len(so)==2
for p in so:print(hashlib.sha256(p.read_bytes()).hexdigest(),p)
print('target built')
