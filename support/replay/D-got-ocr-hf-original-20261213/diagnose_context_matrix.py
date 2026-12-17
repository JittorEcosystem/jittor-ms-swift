import torch,numpy as np,json,os
from pathlib import Path
assert torch.cuda.device_count()==0
native=os.environ.get("D_GOT_NATIVE")=="1"
base=torch.tensor([1.,2.],device="cpu")
numpy=np.array([1.,2.],dtype=np.float32)
rows={}
def observe(label,fn):
 try:
  t=fn();rows[label]={"device":str(t.device),"is_meta":bool(t.is_meta),"dtype":str(t.dtype),"shape":list(t.shape)}
 except Exception as e:rows[label]={"error":type(e).__name__,"message":str(e)[:200]}
observe("outside-fresh",lambda:torch.tensor([1.]))
with torch.device("meta"):
 observe("meta-fresh-tensor",lambda:torch.tensor([1.]))
 observe("meta-fresh-zeros",lambda:torch.zeros(2))
 observe("meta-fresh-empty",lambda:torch.empty(2))
 observe("meta-like-cpu",lambda:torch.empty_like(base))
 observe("meta-explicitcpu-tensor",lambda:torch.tensor([1.],device="cpu"))
 observe("meta-explicitcpu-zeros",lambda:torch.zeros(2,device="cpu"))
 observe("meta-old-cpu-tensor",lambda:base)
 observe("meta-fromnumpy",lambda:torch.from_numpy(numpy))
 observe("meta-copy-existing-tensor",lambda:torch.tensor(base))
 with torch.device("cpu"):
  observe("nested-cpu-tensor",lambda:torch.tensor([1.]))
  observe("nested-cpu-zeros",lambda:torch.zeros(2))
 observe("nested-exit-meta",lambda:torch.tensor([1.]))
 try:
  with torch.device("cpu"):raise RuntimeError("expected")
 except RuntimeError:pass
 observe("nested-exception-meta",lambda:torch.tensor([1.]))
observe("exit-outside-cpu",lambda:torch.tensor([1.]))
report={"native":native,"GPU_used":0,"rows":rows,"diagnostic_only":True}
Path(__file__).with_name("context-matrix-native.json" if native else "context-matrix-candidate-before.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report))
