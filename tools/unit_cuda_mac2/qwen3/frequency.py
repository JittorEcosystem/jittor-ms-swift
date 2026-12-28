"""Independent FP32 RoPE power evaluation for the Qwen3 decoder."""
import ctypes,hashlib,json,os
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
def frequencies(theta,dim):
    libpath=base.parent/'mac2-guard26/standalone.so'
    assert hashlib.sha256(libpath.read_bytes()).hexdigest()=='c755c916df66b42878df348378d8a01732aed13086b8b73ae8e583fe768b0343'
    power=ctypes.CDLL(str(libpath)).xpowf
    power.argtypes=[ctypes.c_float,ctypes.c_float]
    power.restype=ctypes.c_float
    return np.reciprocal(np.array([power(theta,i/dim) for i in range(0,dim,2)],dtype=np.float32))
