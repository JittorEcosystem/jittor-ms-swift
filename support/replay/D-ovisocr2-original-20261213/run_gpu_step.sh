#!/usr/bin/env bash
set -euo pipefail
P=$1
CODE=$2
OUT=$3
save_cache() {
 rc=$?
 trap - EXIT
 python3 "$CODE/save_runtime_cache.py" "$OUT" > "$OUT/cache-preservation.console.log" 2>&1 || true
 exit "$rc"
}
trap save_cache EXIT
"$P" "$CODE/preflight_gpu_runtime.py" --out "$OUT/gpu-runtime" > "$OUT/gpu-runtime.console.log" 2>&1
export F_OVISOCR2_OUT="$OUT/first-prefill"
"$P" "$CODE/probe_first_prefill.py" > "$OUT/first-prefill.console.log" 2>&1
export F_OVISOCR2_OUT="$OUT/original"
"$P" "$CODE/run_original_observed.py" > "$OUT/original.console.log" 2>&1
