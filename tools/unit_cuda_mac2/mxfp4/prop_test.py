from pathlib import Path
import re,ctypes,os
from unittest.mock import patch
import device_attribute as d
import torch
assert os.environ['CUDA_VISIBLE_DEVICES']==''
head=Path(os.environ['nvcc_path']).resolve().parents[1]/'include/cuda.h'
assert re.search(r'CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN\s*=\s*97,',head.read_text())
props=torch.cuda.get_device_properties(0)
assert type(props).__name__=='_DeviceProps'
try:
 print(props.shared_memory_per_block_optin)
except AttributeError as exc:print('reproduced',exc)
else:raise AssertionError('already supported')
class Fixture:
 def cuInit(self,flags):return 0
 def cuDeviceGet(self,target,i):
  assert i==0
  target._obj.value=19
  return 0
 def cuDeviceGetAttribute(self,target,attribute,dev):
  assert attribute==97 and dev.value==19
  target._obj.value=123456
  return 0
d.attach(type(props))
with patch.object(ctypes,'CDLL',return_value=Fixture()):
 assert torch.cuda.get_device_properties(0).shared_memory_per_block_optin==123456
d.optin.cache_clear()
print('PASS metadata transport only, no GPU')
