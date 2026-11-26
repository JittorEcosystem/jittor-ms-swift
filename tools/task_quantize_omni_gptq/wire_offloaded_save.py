from pathlib import Path
import sys

p = Path(sys.argv[1])
s = p.read_text()
a = 'if tensor == "" or (isinstance(tensor, torch.Tensor) and tensor.device.type == "meta"):'
b = 'if (isinstance(tensor, str) and tensor == "") or (isinstance(tensor, torch.Tensor) and tensor.device.type == "meta"):'
assert s.count(a) == 1
p.write_text(s.replace(a, b))
