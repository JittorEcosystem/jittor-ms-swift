import math,ctypes,numpy as np,hashlib
from numpy.lib.function_base import _i0A
f=np.float32
libm=ctypes.CDLL('libm.so.6')
def fn(name):
 op=getattr(libm,name);op.restype=ctypes.c_float;op.argtypes=[ctypes.c_float]
 return lambda x:f(op(x))
expf,sinf=map(fn,('expf','sinf'))
def i0(x):
 y=x/f(2)-f(2)
 a,b=f(_i0A[0]),f(0)
 for c in _i0A[1:]:
  a,b,d=y*a-b+f(c),a,b
 return expf(x)*(a-d)*f(.5)
def kaiser():
 beta=f(.1102*(2.285*5*math.pi*1.2+7.95-8.7))
 z=(np.arange(12,dtype='f')-f(5.5))/f(5.5)
 return np.array([i0(v)/i0(beta) for v in beta*np.sqrt(1-z*z)])
def window():
 k=kaiser()
 p=(np.arange(12,dtype='f')-f(5.5))*f(.5)*f(math.pi)
 s=np.array([sinf(v)/v for v in p])
 bits=s.view('uint32')
 s=((bits+0x7fff+((bits>>16)&1))&0xffff0000).view('f')
 v=k*s*f(.5)
 return v/v.reshape(3,4).sum(axis=0).sum()
