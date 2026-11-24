import os
from swift.dataset import DatasetMeta,register_dataset
from swift.dataset.dataset.llm import SelfCognitionPreprocessor
pre=SelfCognitionPreprocessor()
pre.set_name_author(("swift-robot","swift-robot"),("swift","swift"))
register_dataset(DatasetMeta(dataset_name="t04_official_self_cognition",dataset_path=os.environ["T04_REFT_DATA_PATH"],preprocess_func=pre))

import hashlib
import json
from pathlib import Path
import torch
from swift.trainers.seq2seq_trainer import Seq2SeqTrainer

original = Seq2SeqTrainer.training_step
audit = Path(os.environ["REFT_EPOCH_OUTPUT"]).with_suffix(".microbatches.jsonl")

def capture(self, model, inputs, *args, **kwargs):
    import jittor as jt
    assert isinstance(inputs["input_ids"], jt.Var)
    assert jt.core.backend_fallback_count() == 0
    row = {}
    for key in ("input_ids", "labels", "attention_mask"):
        value = inputs.get(key)
        if value is not None:
            x = value.detach().cpu().long().numpy()
            row[key] = {"shape": list(x.shape), "sha256": hashlib.sha256(x.tobytes()).hexdigest()}
    result = original(self, model, inputs, *args, **kwargs)
    assert torch.isfinite(result).all().item()
    assert jt.core.backend_fallback_count() == 0
    row["loss"] = float(result.detach().float().cpu().item())
    row["optimizer_step_before"] = self.state.global_step
    with audit.open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")
    return result

Seq2SeqTrainer.training_step = capture
