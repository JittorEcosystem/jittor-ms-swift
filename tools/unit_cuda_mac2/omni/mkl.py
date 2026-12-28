import ctypes as C, os,hashlib,numpy as np
from pathlib import Path
lib=C.CDLL(str(Path(os.environ['MKLDIR'])/'libmkl_rt.so.2'))
def vml(k,x,mode):
 f=getattr(lib,'vms'+k)
 f.argtypes=[C.c_int,C.c_void_p,C.c_void_p,C.c_longlong]
 f.restype=None
 y=np.empty_like(x)
 f(y.size,x.ctypes.data,y.ctypes.data,mode)
 return y
def pos(mode):
 freq=vml('Exp',np.float32(-np.log(10000)/639)*np.arange(640,dtype='f'),mode)
 t=np.arange(1500,dtype='f')[:,None]*freq[None,:]
 return np.concatenate([vml('Sin',t,mode),vml('Cos',t,mode)],axis=1)
