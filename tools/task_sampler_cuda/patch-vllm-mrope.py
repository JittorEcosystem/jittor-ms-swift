from pathlib import Path
import sys

target = Path(sys.argv[1])
source = target.read_text()
old = "            dtype=out.dtype,"
new = '            dtype=np.int64 if str(out.dtype) == "torch.int64" else out.dtype,'
assert source.count(old) == 1 and target.is_symlink()
source = source.replace(old, new)
compile(source, str(target), "exec")
target.unlink()
target.write_text(source)
