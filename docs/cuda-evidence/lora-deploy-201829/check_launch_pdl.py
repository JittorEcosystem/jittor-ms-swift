import dis
import jittor
import torch
import triton
import triton.language as tl
from jittor.compat.triton import backend

assert any(x.argval == 'parameters' for x in dis.get_instructions(backend._run)), backend.__file__
@triton.jit
def declared(dst, launch_pdl: tl.constexpr):
    tl.store(dst, 2 if launch_pdl else 7)

x=torch.zeros(1, dtype=torch.int32, device="cuda")
assert isinstance(x,jittor.Var)
declared[(1,)](x, launch_pdl=False)
assert x.item() == 7
print("LORA_TRITON_PDL_BINDING_PASSED", flush=True)
