import inspect,ast
from pathlib import Path
import triton_kernels
from triton.backends.nvidia.compiler import CUDABackend
from triton.backends.compiler import GPUTarget
from arch_option import options,install
source=Path(triton_kernels.__file__).parent/'matmul_ogs_details/_matmul_ogs.py'
fn=next(n for n in ast.parse(source.read_text()).body if getattr(n,'name','')=='_matmul_ogs')
sig=inspect.Signature([inspect.Parameter(p.arg,inspect.Parameter.POSITIONAL_OR_KEYWORD) for p in fn.args.args])
def kernel():pass
kernel.__signature__=sig
args=[0]*len(sig.parameters)
kw={'arch':None}
try:sig.bind(*args,**kw)
except TypeError as exc:assert "unexpected keyword argument 'arch'" in str(exc)
else:raise AssertionError()
sig.bind(*args,**options(kernel,kw))
assert options(kernel,{'arch':'sm89'})=={'arch':'sm89'}
assert options(lambda arch:arch,kw)==kw
backend=CUDABackend(GPUTarget("cuda",89,32))
assert backend.parse_options(kw).arch==backend.parse_options({}).arch=='sm89'
install()
print('PASS null arch equivalence',len(sig.parameters))
