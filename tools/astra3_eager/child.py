import os,sys,subprocess
from pathlib import Path
def verify():
 import torch,jittor,vllm
 from vllm.v1.sample.ops.topk_topp_sampler import flashinfer_sampler_supported
 assert not flashinfer_sampler_supported() and not vllm.envs.VLLM_USE_FLASHINFER_SAMPLER
 assert issubclass(torch.Tensor,jittor.Var)
 print("actual",vllm.__file__,flush=True)
 assert Path(vllm.__file__).resolve().is_relative_to(os.environ["EAGER_ROOT"])
 assert "self.enforce_eager = True" in Path(vllm.__file__).with_name("engine").joinpath("arg_utils.py").read_text()
if __name__=='__main__':
 verify()
 if len(sys.argv)>1:
  import vllm.entrypoints.openai.api_server
  print('server import ok')
 print('env',os.environ['PYTHONPATH'][:300],flush=True)
 if len(sys.argv)==1:
  subprocess.run([sys.executable,'-m','child','worker'],check=True)
