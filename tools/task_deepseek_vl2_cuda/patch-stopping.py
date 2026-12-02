from pathlib import Path
import sys
path = Path(sys.argv[1]) / "transformers/generation/stopping_criteria.py"
source = path.read_text()
old = "        is_done = torch.full((input_ids.shape[0],), False, device=input_ids.device)"
new = "        is_done = torch.zeros((input_ids.shape[0],), dtype=torch.bool, device=input_ids.device).bool()"
if new not in source:
    assert source.count(old) == 1
    source = source.replace(old, new)
    compile(source, str(path), "exec")
    path.write_text(source)
