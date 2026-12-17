from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


checkpoint, inference = map(Path, sys.argv[1:3])
state = json.loads((checkpoint / "trainer_state.json").read_text())
adapter_config = json.loads((checkpoint / "adapter_config.json").read_text())
assert state["global_step"] == state["max_steps"] and state["epoch"] >= 0.999
assert checkpoint.name == f'checkpoint-{state["global_step"]}'
assert adapter_config["r"] == 8 and adapter_config["lora_alpha"] == 32
model_path = adapter_config["base_model_name_or_path"].lower().replace("_", "-")
assert "qwen2-vl-2b-instruct" in model_path
evaluation = [entry for entry in state["log_history"] if "eval_loss" in entry]
assert evaluation and all(math.isfinite(entry["eval_loss"]) for entry in evaluation)
assert evaluation[-1]["step"] == state["global_step"]
adapter = checkpoint / "adapter_model.safetensors"
with adapter.open("rb") as stream:
    header_size = int.from_bytes(stream.read(8), "little")
    names = [name for name in json.loads(stream.read(header_size)) if name != "__metadata__"]
assert names and all(".lora_A." in name or ".lora_B." in name for name in names)
assert len({name.split(".lora_")[0] for name in names}) * 2 == len(names)
receipt = inference / "receipt.json"
rows = json.loads(receipt.read_text())
assert [row["sample"] for row in rows] == list(range(10))
assert all(row["prediction"].strip() and row["reference"].strip() for row in rows)
assert len(list(inference.glob("*.png"))) == 10
print(json.dumps({
    "optimizer_steps": state["global_step"],
    "epoch": state["epoch"],
    "evaluations": len(evaluation),
    "final_eval_loss": evaluation[-1]["eval_loss"],
    "trainable_adapter_tensors": len(names),
    "adapter_sha256": digest(adapter),
    "trainer_state_sha256": digest(checkpoint / "trainer_state.json"),
    "predictions": len(rows),
    "pngs": len(rows),
    "exact_matches": sum("".join(row["reference"].split()) == "".join(row["prediction"].split()) for row in rows),
    "prediction_receipt_sha256": digest(receipt),
    "png_sha256_by_sample": [digest(inference / f"{idx}.png") for idx in range(10)],
}, indent=2))
