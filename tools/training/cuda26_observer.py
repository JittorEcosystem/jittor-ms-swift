"""Read-only observers for the CUDA-26 public SFT lifecycle.

The wrappers call the original Swift methods unchanged and only append the
labels entering loss computation and the untrimmed generation result returned
by the template's existing generate call.
"""

import json
import os
from pathlib import Path


def _append(path, record):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def install():
    labels_path = os.environ["CUDA26_LABELS_RECEIPT"]
    generation_path = os.environ["CUDA26_GENERATION_RECEIPT"]

    from swift.trainers.seq2seq_trainer import Seq2SeqTrainer
    from swift.infer_engine.transformers_engine import TransformersEngine

    original_compute_loss = Seq2SeqTrainer.compute_loss
    original_infer_full = TransformersEngine._infer_full

    def observed_compute_loss(self, model, inputs, *args, **kwargs):
        labels = inputs.get("labels")
        if labels is not None:
            values = labels.detach().cpu().tolist()
            flat = [token for row in values for token in row]
            _append(labels_path, {
                "phase": "train" if model.training else "eval",
                "shape": list(labels.shape),
                "labels": values,
                "ignore_index": -100,
                "supervised_token_count": sum(token != -100 for token in flat),
                "masked_token_count": sum(token == -100 for token in flat),
            })
        return original_compute_loss(self, model, inputs, *args, **kwargs)

    def observed_infer_full(self, inputs, *, generation_config, adapter_request,
                            request_config, template_inputs):
        original_generate = self.template.generate
        generated = {}

        def capture_generate(model, **generate_kwargs):
            result = original_generate(model, **generate_kwargs)
            sequences = (
                result.get("sequences") if hasattr(result, "get")
                else getattr(result, "sequences", None)
            )
            if sequences is not None:
                raw = sequences.detach().cpu().tolist()
                input_ids = generate_kwargs.get("input_ids")
                prompt_width = int(input_ids.shape[-1]) if input_ids is not None else None
                generated["raw_sequences"] = raw
                generated["prompt_width"] = prompt_width
                generated["raw_generated_suffix"] = (
                    [row[prompt_width:] for row in raw] if prompt_width is not None else None
                )
            return result

        self.template.generate = capture_generate
        try:
            responses = original_infer_full(
                self, inputs, generation_config=generation_config,
                adapter_request=adapter_request, request_config=request_config,
                template_inputs=template_inputs)
        finally:
            self.template.generate = original_generate

        _append(generation_path, {
            "capture": "template.generate return value before Swift decoding",
            "token_ids_kind": "raw model generation sequences",
            **generated,
        })
        return responses

    Seq2SeqTrainer.compute_loss = observed_compute_loss
    TransformersEngine._infer_full = observed_infer_full
