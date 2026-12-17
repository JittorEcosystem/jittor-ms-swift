import os,json,hashlib,sys,importlib.metadata,importlib
from pathlib import Path
import numpy as np
import torch
import jittor as jt
from install_torch_checks import install
install()
assert hasattr(torch,"_torch_compat_install_context") and torch.cuda.device_count()==0 and jt.flags.use_cuda==0
here=Path(__file__).parent;assets=json.loads((here/"assets-reverified.json").read_text())
core=Path(os.environ["JITTOR_SOURCE_ROOT"]);identity=json.loads((here/"source-identity-r17.json").read_text())
for name,row in identity["files"].items():assert hashlib.sha256((core/name).read_bytes()).hexdigest()==row["after_sha256"],name
saved=torch.get_default_dtype()
torch.set_default_dtype(torch.bfloat16)
try:
 module=torch.nn.Conv3d(3,8,kernel_size=(2,16,16),stride=(2,16,16))
 assert module.weight.dtype==torch.bfloat16 and module.bias.dtype==torch.bfloat16 and module.weight.device.type=="cpu"
finally:torch.set_default_dtype(saved)
import decord,qwen_vl_utils
import transformers
from transformers import AutoConfig,AutoProcessor
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
from swift.infer_engine import TransformersEngine,RequestConfig
config=AutoConfig.from_pretrained(assets["model"],local_files_only=True)
assert config.model_type=="qwen3_5" and config.architectures==["Qwen3_5ForConditionalGeneration"]
processor=AutoProcessor.from_pretrained(assets["model"],local_files_only=True)
from PIL import Image
image=Image.open(assets["media"]).convert("RGB")
processed=processor.image_processor(images=[image],return_tensors="np")
pixels=np.asarray(processed["pixel_values"])
assert pixels.dtype==np.float32 and pixels.ndim==2 and pixels.shape[-1]==1536,pixels.shape
report=dict(passed=True,GPU_used=0,model_type=config.model_type,processor_class=type(processor).__name__,direct_CPU_pixel_shape=list(pixels.shape),
 direct_CPU_pixel_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),direct_CPU_pixel_is_diagnostic_not_injected=True,
 Conv3d_BF16_owned_constructor_passed=True,source_core=str(core),transformers=transformers.__version__,transformers_file=transformers.__file__,
 qwen_vl_utils=importlib.metadata.version("qwen-vl-utils"),qwen_vl_utils_file=qwen_vl_utils.__file__,decord=decord.__version__,decord_file=decord.__file__,
 python=sys.version,original_max_tokens=4096,official_acceptance_credit=False)
import pytest
rc=int(pytest.main(["--collect-only","-q",str(here/"test_vision_original.py")+"::test_ovis_ocr2"]))
assert rc==0
report["original_node_collected"]=True
(here/"offline-runtime-preflight.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report))
