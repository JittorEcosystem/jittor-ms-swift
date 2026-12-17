import importlib,hashlib,json,os
from pathlib import Path
import jittor as jt
m=importlib.import_module('jittor.backends.cuda.kernels.cublas.lt_linear_cuda')
p=Path(m.__file__).resolve()
assert p==Path(os.environ['JITTOR_SOURCE_ROOT'])/'backends/cuda/kernels/cublas/lt_linear_cuda.py'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='4950e0c20728b351f6943a1e8dbcf7c4ecc0fc75bf54101681f5a9231eb56db5'
s=m._source(4900,768,2304,'bfloat16',True)
assert hashlib.sha256(s.encode()).hexdigest()=='ad0003a86550282d18db428f38b54e4e35afdd6ea6a4fe1798f37d6f03bc4ceb'
report=dict(GPU_used=0,passed=True,actual_helper_file=str(p),helper_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),existing_generated_kernel_sha256=hashlib.sha256(s.encode()).hexdigest(),CPU_cache_path=jt.compiler.cache_path)
Path(__file__).with_name('offline-helper-identity.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
