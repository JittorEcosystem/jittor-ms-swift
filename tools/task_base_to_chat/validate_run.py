#!/usr/bin/env python3
"""Validate the task-local public SFT, generation, sample and update receipts."""

import argparse
import json
import math
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


parser = argparse.ArgumentParser()
parser.add_argument("--run-dir", required=True, type=Path)
parser.add_argument("--input-manifest", required=True, type=Path)
parser.add_argument("--runtime-report", required=True, type=Path)
args = parser.parse_args()

run = args.run_dir
manifest = json.loads(args.input_manifest.read_text())
runtime = json.loads(args.runtime_report.read_text())
assets = json.loads((run / "asset-manifest.json").read_text())
labels_receipts = read_jsonl(run / "actual-labels.jsonl")
generation_receipts = read_jsonl(run / "raw-generation-token-ids.jsonl")
trainer = json.loads((run / "trainer-update.json").read_text())
output_dir = next((run / "output").glob("v*/"))
artifact_dir = output_dir / "checkpoint-1"
predictions = read_jsonl(artifact_dir / "predict.jsonl")
state_path = artifact_dir / "trainer_state.json"
state = json.loads(state_path.read_text())

assert runtime["status"] == "passed"
assert assets["local_only"] is True and assets["model_type"] == "qwen2"
assert assets["architectures"] == ["Qwen2ForCausalLM"]
assert runtime["framework_source_commit"] == "f82913e38fbf0487e64a898449a75e1021e520c4"
assert runtime["swift_upstream_commit"] == "ff5128777dd3dc5538f1a95fbcc29442c327d7d2"
assert trainer["global_step"] == 1 and len(trainer["optimizer_steps"]) == 1
assert trainer["optimizer_steps"][0]["step"] == 1
assert trainer["changed_lora_tensors"], "LoRA weights did not change"
assert trainer["losses"] and all(math.isfinite(record["loss"]) for record in trainer["losses"])
assert labels_receipts, "loss path did not expose actual labels"
assert any(row["supervised_token_count"] > 0 for row in labels_receipts)
assert any(row["masked_token_count"] > 0 for row in labels_receipts)

eval_data = read_jsonl(run.parents[1] / "input/eval.jsonl")
eval_samples = [manifest["samples"][i] for i in manifest["eval_indices"]]
assert len(predictions) == 1, f"expected one held-out prediction, got {len(predictions)}"
prediction = predictions[0]
assert prediction["response"].strip(), "generation returned empty text"
matched_samples = [sample for sample in eval_data
                   if any(message.get("role") == "user"
                          and message.get("content") in json.dumps(prediction["messages"], ensure_ascii=False)
                          for message in sample["messages"])]
assert len(matched_samples) == 1, "prediction cannot be uniquely matched to held-out conversation"
sample = matched_samples[0]
assert sample["sample_id"] in {item["sample_id"] for item in eval_samples}
assistant_labels = [message["content"] for message in sample["messages"]
                    if message.get("role") == "assistant"]
assert assistant_labels and prediction["labels"] == assistant_labels[-1]

assert generation_receipts, "raw model.generate return IDs were not observed"
generation_record = generation_receipts[0]
assert generation_record["token_ids_kind"] == "raw model generation sequences"
assert generation_record["raw_sequences"] and generation_record["raw_generated_suffix"] is not None
assert all(isinstance(token, int) for row in generation_record["raw_sequences"] for token in row)

metrics = {}
for record in state.get("log_history", []):
    metrics.update({key: value for key, value in record.items() if key.startswith("eval_")})
nlg = {key: value for key, value in metrics.items()
       if key in {"eval_rouge-1", "eval_rouge-2", "eval_rouge-l", "eval_bleu-4"}}
assert "eval_rouge-l" in nlg, f"public NLG metric absent: {metrics}"

summary = {
    "status": "passed",
    "runtime": {key: runtime.get(key) for key in (
        "downstream_commit", "swift_upstream_commit", "framework_source_commit",
        "hardware", "probe_device", "fallback_before", "fallback_after")},
    "model": {"path": assets["model_path"], "model_type": assets["model_type"],
              "architectures": assets["architectures"], "asset_sha256": {
                  name: value["sha256"] for name, value in assets["assets"].items()}},
    "optimizer_steps": trainer["optimizer_steps"],
    "changed_lora_tensors": trainer["changed_lora_tensors"],
    "observed_labels": [{key: row.get(key) for key in (
        "phase", "shape", "supervised_token_count", "masked_token_count")}
        for row in labels_receipts],
    "prediction_sample_id": sample["sample_id"],
    "prediction_labels": prediction["labels"],
    "generated_text": prediction["response"],
    "raw_model_generation_token_ids": generation_record["raw_generated_suffix"],
    "nlg_metrics_serialized_text_tokens": nlg,
    "generated_token_ids_and_metric_tokens_are_distinct_artifacts": True,
}
print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
