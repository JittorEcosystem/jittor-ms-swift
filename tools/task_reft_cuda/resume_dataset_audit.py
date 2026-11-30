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
import numpy as np
from swift.trainers.seq2seq_trainer import Seq2SeqTrainer

original = Seq2SeqTrainer.training_step
audit = Path(os.environ["REFT_OUTPUT"]).with_suffix(".microbatches.jsonl")

def capture(self, model, inputs, *args, **kwargs):
    if self.state.global_step == 1 and not getattr(self, "_reft_resume_inputs_audited", False):
        self._reft_resume_inputs_audited = True
        state = {}
        effective_values = {}
        for name, module in model.named_modules():
            if type(module).__name__ != "LoreftIntervention":
                continue
            rotation = module.rotate_layer.parametrizations.weight
            params = [rotation.original, module.learned_source.weight, module.learned_source.bias,
                      rotation[0].base, module.rotate_layer.weight]
            values = [param.detach().cpu().float().numpy() for param in params]
            state[name] = [hashlib.sha256(value.tobytes()).hexdigest() for value in values]
            effective_values[str(len(state) - 1)] = values[-1]
        assert len(state) == 28
        np.savez(audit.with_suffix(".effective.npz"), **effective_values)
        audit.with_suffix(".boundary.json").write_text(json.dumps(state, sort_keys=True) + "\n")
    row = {}
    for key in ("input_ids", "labels", "attention_mask"):
        value = inputs.get(key)
        if value is not None:
            x = value.detach().cpu().long().numpy()
            row[key] = {"shape": list(x.shape), "sha256": hashlib.sha256(x.tobytes()).hexdigest()}
    result = original(self, model, inputs, *args, **kwargs)
    assert torch.isfinite(result).all().item()
    row["loss"] = float(result.detach().float().cpu().item())
    row["optimizer_step_before"] = self.state.global_step
    with audit.open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")
    return result

Seq2SeqTrainer.training_step = capture
