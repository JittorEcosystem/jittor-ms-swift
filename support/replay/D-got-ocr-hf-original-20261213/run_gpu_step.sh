#!/usr/bin/env bash
set -euo pipefail
P=$1
CODE=$2
OUT=$3
"$P" "$CODE/preflight_gpu_runtime.py" --out "$OUT/gpu-runtime" > "$OUT/gpu-runtime.console.log" 2>&1
export F_GOT_OCR_HF_OUT="$OUT/frozen-LM"
export D_GOT_LAYER_REFERENCE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/server-codex/migration-20261108/workers/support-unit-sol-d/evidence/got-ocr-hf-extra-20261212/r16-frozen-lm/job-259729/native-layers
"$P" "$CODE/probe_frozen_lm.py" > "$OUT/frozen-LM.console.log" 2>&1
"$P" "$CODE/gate_frozen_LM.py" "$OUT/frozen-LM/report.json" > "$OUT/frozen-LM-gate.console.log" 2>&1
export F_GOT_OCR_HF_OUT="$OUT/original"
mkdir "$F_GOT_OCR_HF_OUT"
"$P" "$CODE/run_original_observed.py" > "$OUT/original.console.log" 2>&1
