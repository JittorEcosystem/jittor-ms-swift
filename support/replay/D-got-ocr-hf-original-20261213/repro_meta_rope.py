import json,os
from pathlib import Path
import numpy as np
import torch
from transformers import Qwen2Config,Qwen2Model
from transformers.modeling_utils import get_torch_context_manager_or_global_device
native=os.environ.get("D_GOT_NATIVE")=="1"
assert torch.cuda.device_count()==0
original=torch.get_default_dtype()
torch.set_default_dtype(torch.bfloat16)
config=Qwen2Config(hidden_size=64,intermediate_size=128,num_hidden_layers=1,num_attention_heads=1,num_key_value_heads=1,vocab_size=16,rope_theta=1000000.0)
report={"native":native,"GPU_used":0}
with torch.device("meta"):
 report["fresh_tensor_device_inside_meta"]=str(torch.tensor([]).device)
 report["HF_detected_context"]=str(get_torch_context_manager_or_global_device())
 model=Qwen2Model(config)
 report["rotary_initialized_inside_meta"]=getattr(model.rotary_emb,"_is_hf_initialized",False)
 report["root_initialized_inside_meta"]=getattr(model,"_is_hf_initialized",False)
torch.set_default_dtype(original)
model._move_missing_keys_from_meta_to_device(set(model.state_dict()),{"":"cpu"},None,None)
model._initialize_missing_keys(False)
freq=model.rotary_emb.inv_freq.float().cpu().numpy()
expected=np.power(np.float32(1000000),-np.arange(0,64,2,dtype=np.float32)/64)
report.update(inv_freq_values=freq.tolist(),nonzero=int(np.count_nonzero(freq)),max_abs=float(np.abs(freq-expected).max()),rotary_initialized_after_load=getattr(model.rotary_emb,"_is_hf_initialized",False))
Path(__file__).with_name("meta-rope-native.json" if native else "meta-rope-candidate.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report))
