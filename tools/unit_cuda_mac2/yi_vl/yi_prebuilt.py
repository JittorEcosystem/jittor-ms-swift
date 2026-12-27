"""Use the prebuilt extension with the official backend wrapper and loaded runtime."""
import hashlib,importlib.util,os,sys
from pathlib import Path
import jittor as jt
from jittor.compat.shim.backends import flash_attention as api

base=Path(__file__).resolve().parent
root=Path(os.environ["YI_FLASH_SOURCE"])
cache=Path(jt.compiler.cache_path).resolve()
assert cache.is_relative_to((base/'candidate/cachefa35').resolve())
assert cache.name=='cu12.2.140_pipcu122_397095476037_sm_89'
assert os.environ['JITTOR_FLASH_ATTN_HEAD_DIMS']=='96,128'
assert os.environ['JITTOR_FLASH_ATTN_DTYPES']=='bf16'
def dependencies():
    result=set()
    for line in Path('/proc/self/maps').read_text().splitlines():
        p=Path(line.split()[-1])
        if p.name.startswith(('jittor_core.cpython-','jit_utils_core.cpython-')):
            result.add(p)
    return result
before=dependencies()
assert len(before)==2 and all(p.parent in (cache,cache.parent) for p in before),before
ref=next((base/'candidate/cachefa35').glob('.cache/jittor/jt*/g*/*/Linux-6.1.194-xbe/arch3291d09583/*/astra2sr57/cfg1bd8b6cc/'+cache.name))
def headers(d):
    return {p.name:p.read_bytes().replace(str(d.parent).encode(),b'<absolute-build-path>') for p in (d/'gen').glob('*.h')}
assert headers(cache) and headers(cache)==headers(ref)
mods={}
for line in (base/'fa.sha').read_text().splitlines():
    digest,rel=line.split()
    p=base/rel
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
    name=p.name.split('.')[0]
    spec=importlib.util.spec_from_file_location(name,p)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mods[name]=mod
assert dependencies()==before
backend=api._make_official_backend(mods['flash_attn_2_cuda_jittor'],root,mods['flash_attn_2_cuda_jittor_packed'])
globals().update({key:value for key,value in vars(backend).items() if not key.startswith('__')})
print('Verified FlashAttention modules',list(mods),str(cache),flush=True)
