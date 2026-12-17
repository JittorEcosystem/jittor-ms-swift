"""Reference-only CPU audit of an independently linked SLEEF pow library."""
import argparse,ctypes,hashlib,json
from pathlib import Path
import numpy as np
import torch
p=argparse.ArgumentParser();p.add_argument('library',type=Path);p.add_argument('native_inv',type=Path);p.add_argument('out',type=Path);p.add_argument('--variant',choices=['auto','avx2','avx512'],default='auto');a=p.parse_args()
assert torch.cuda.device_count()==0 and not hasattr(torch,'_torch_compat_install_context')
lib=ctypes.CDLL(str(a.library));assert lib.d_sleef_cpu_available()
f=getattr(lib,{'auto':'d_sleef_pow_f32','avx2':'d_sleef_pow_f32_avx2','avx512':'d_sleef_pow_f32_avx512'}[a.variant]);ptr=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS');f.argtypes=[ctypes.c_int64,ptr,ptr,ptr];f.restype=ctypes.c_int
rng=np.random.default_rng(20261212);rows=[]
def check(name,x,y):
    x=np.ascontiguousarray(x,dtype=np.float32);y=np.ascontiguousarray(y,dtype=np.float32);out=np.empty_like(x);assert f(x.size,x,y,out)==0
    ref=torch.pow(torch.from_numpy(x),torch.from_numpy(y)).numpy()
    ids=np.flatnonzero((out.view('uint32')!=ref.view('uint32')) & ~(np.isnan(out)&np.isnan(ref)))
    rows.append(dict(name=name,n=x.size,unequal_excluding_nan_payloads=len(ids),nan_locations_equal=bool(np.array_equal(np.isnan(out),np.isnan(ref))),first=None if not len(ids) else int(ids[0])))
    return out
for n in [0,1,15,16,17,31,32,33,48,63,64,65,127,128,129,4096,4097,32769,65536]:
    check('positive_tail_'+str(n),np.exp(rng.uniform(-8,8,n)),rng.uniform(-4,4,n))
check('negative_integer_exponents',-np.exp(rng.uniform(-4,4,1025)),rng.integers(-6,7,1025))
x=np.resize(np.array([0.,-0.,1.,-1.,2.,-2.,np.inf,-np.inf,np.nan],dtype=np.float32),129);y=np.resize(np.array([0.,1.,2.,3.,-1.,.5,np.inf,-np.inf,np.nan],dtype=np.float32),129);check('exceptional_values',x,y)
x=np.full(64,1e6,dtype=np.float32);y=np.arange(64,dtype=np.float32)/64;out=check('original_rope_64',x,y);ref=torch.pow(1e6,torch.from_numpy(y)).numpy();frozen=np.load(a.native_inv)
r=dict(variant=a.variant,diagnostic_only=True,official_pass_credit=False,gpu_used=0,library_sha256=hashlib.sha256(a.library.read_bytes()).hexdigest(),original_pow_all64_bitwise=bool(np.array_equal(out.view('u4'),ref.view('u4'))),original_inverse_all64_bitwise=bool(np.array_equal((np.float32(1)/out).view('u4'),frozen.view('u4'))),rows=rows)
r['passed']=r['original_pow_all64_bitwise'] and r['original_inverse_all64_bitwise'] and all(x['unequal_excluding_nan_payloads']==0 and x['nan_locations_equal'] for x in rows)
a.out.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r));assert r['passed']
