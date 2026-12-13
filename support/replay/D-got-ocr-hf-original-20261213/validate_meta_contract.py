import json,os,hashlib,runpy,threading
from pathlib import Path
import torch
assert hasattr(torch,"_torch_compat_install_context") and torch.cuda.device_count()==0
here=Path(__file__).parent
runpy.run_path(str(here/"diagnose_context_matrix.py"),run_name="__main__")
n=json.loads((here/"context-matrix-native.json").read_text())["rows"]
c=json.loads((here/"context-matrix-candidate-before.json").read_text())["rows"]
assert n==c,[(k,n[k],c[k]) for k in n if n[k]!=c[k]]
(here/"context-matrix-candidate-before.json").rename(here/"context-matrix-candidate-after.json")
runpy.run_path(str(here/"repro_meta_rope.py"),run_name="__main__")
hf=json.loads((here/"meta-rope-candidate.json").read_text())
assert hf["fresh_tensor_device_inside_meta"]=="meta" and hf["HF_detected_context"]=="meta"
assert not hf["rotary_initialized_inside_meta"] and not hf["root_initialized_inside_meta"]
assert hf["nonzero"]==32 and hf["max_abs"]<1e-7 and hf["rotary_initialized_after_load"]
checks=[]
for dtype in [torch.float16,torch.bfloat16,torch.float32,torch.float64]:
 with torch.device("meta"):
  x=torch.tensor([1.,2.],dtype=dtype,requires_grad=True)
 assert x.is_meta and str(x.device)=="meta" and x.dtype==dtype and x.requires_grad
 checks.append(str(dtype))
ready=threading.Event();done=threading.Event();thread_report={}
def worker():
 try:
  with torch.device("meta"):
   thread_report["inside"]=str(torch.tensor([1.]).device);ready.set();assert done.wait(10)
  thread_report["outside"]=str(torch.tensor([1.]).device)
 except BaseException as e:thread_report["error"]=repr(e);ready.set()
thread=threading.Thread(target=worker);thread.start();assert ready.wait(10)
main_device=str(torch.tensor([1.]).device);done.set();thread.join(10)
assert not thread.is_alive() and main_device=="cpu" and thread_report=={"inside":"meta","outside":"cpu"},thread_report
from jittor.compat.torch import types as types_module
from jittor.compat.torch.installers import factories
from jittor.compat.torch.installers import tensor as tensor_module
core=Path(os.environ["JITTOR_SOURCE_ROOT"])
for module in [types_module,factories,tensor_module]:assert Path(module.__file__).is_relative_to(core),module.__file__
identity=json.loads((here/"source-identity-r17.json").read_text())
for name,row in identity["files"].items():assert hashlib.sha256((core/name).read_bytes()).hexdigest()==row["after_sha256"]
report=dict(passed=True,GPU_used=0,context_cases_exact=15,meta_leaf_dtype_gradient_checks=checks,
 thread_local_context_isolation=True,HF_tiny_actual_meta_constructor_and_buffer_restore=True,
 HF_rope_frequency_max_abs=hf["max_abs"],source_core=str(core),actual_helper_modules=[x.__file__ for x in [types_module,factories,tensor_module]],
 official_acceptance_credit=False)
(here/"offline-meta-contract.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report))
