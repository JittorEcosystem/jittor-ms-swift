import json, sys
from pathlib import Path
import torch
from transformers import AutoModel, AutoTokenizer

root, receipt = map(Path, sys.argv[1:])
assert not getattr(torch, "owner", None), torch.__file__
torch.set_num_threads(6)
data = json.loads((receipt / "vectors.json").read_text())
tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, padding_side="left")
model = AutoModel.from_pretrained(root, local_files_only=True, torch_dtype=torch.float32).eval()
batch = tokenizer(data["texts"], padding=True, return_tensors="pt")
with torch.inference_mode():
    last = model(**batch).last_hidden_state[:, -1]
    expected = torch.nn.functional.normalize(last, dim=-1)
actual = torch.tensor([row["embedding"] for row in data["batch"]["data"]])
cosine = torch.nn.functional.cosine_similarity(actual, expected).tolist()
max_abs = (actual - expected).abs().amax(dim=1).tolist()
norm = actual.norm(dim=1).tolist()
receipt.joinpath("oracle.json").write_text(json.dumps({
    "torch_version": torch.__version__, "device": "cpu", "cosine": cosine,
    "max_abs": max_abs, "candidate_norm": norm, "reference": expected.tolist()
}))
assert min(cosine) >= .999 and max(max_abs) <= .01 and max(abs(v-1) for v in norm)<.01, (cosine, max_abs, norm)
