#!/usr/bin/env python3
"""Verify the pinned public Swift source and required argument names offline."""

import argparse
import hashlib
import json
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("--upstream-source", required=True, type=Path)
parser.add_argument("--installed-source", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()

required_files = {
    "swift/arguments/sft_args.py": ("predict_with_generate", "max_new_tokens", "eval_metric"),
    "swift/trainers/seq2seq_trainer.py": ("prediction_step", "predict_with_generate", "predict.jsonl"),
    "swift/infer_engine/transformers_engine.py": ("def _infer_full", "template.generate", "token_ids"),
    "swift/metrics/nlg.py": ("Serializer.from_tensor", "compute_rouge_bleu"),
}
records = {}
for relative, markers in required_files.items():
    source = args.upstream_source / relative
    installed = args.installed_source / relative
    raw = source.read_bytes()
    installed_raw = installed.read_bytes()
    if hashlib.sha256(raw).digest() != hashlib.sha256(installed_raw).digest():
        raise SystemExit(f"installed Swift source differs from pinned snapshot: {relative}")
    text = raw.decode("utf-8")
    missing = [marker for marker in markers if marker not in text]
    if missing:
        raise SystemExit(f"required public behavior markers missing in {relative}: {missing}")
    records[relative] = {"sha256": hashlib.sha256(raw).hexdigest(), "markers": list(markers)}

args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps({"status": "passed", "swift_source_files": records},
                                  indent=2, sort_keys=True) + "\n")
print(args.output)
