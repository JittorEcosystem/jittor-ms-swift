#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 native|jittor SWIFT_SOURCE MODEL_PATH EVIDENCE_DIR [PORT]" >&2
    exit 2
}

(( $# == 4 || $# == 5 )) || usage
backend=$1
[[ $backend == native || $backend == jittor ]] || usage
source_dir=$(cd "$2" && pwd)
model_dir=$(cd "$3" && pwd)
mkdir -p "$4"
evidence_dir=$(cd "$4" && pwd)
task_dir=$(cd "$(dirname "$0")" && pwd)
port=${5:-18081}
upstream="$source_dir/examples/deploy/agent"
pin=ff5128777dd3dc5538f1a95fbcc29442c327d7d2
[[ $(git -C "$source_dir" rev-parse HEAD) == "$pin" ]]
git -C "$source_dir" diff --quiet "$pin" -- examples/deploy/agent
printf '%s\n' "$pin" > "$evidence_dir/upstream.txt"

work=$(mktemp -d)
server=
sampler=
cleanup() {
    if [[ -n $sampler ]]; then kill "$sampler" 2>/dev/null || true; fi
    if [[ -n $server ]]; then
        kill -- "-$server" 2>/dev/null || true
        wait "$server" 2>/dev/null || true
    fi
    rm -rf -- "$work"
}
trap cleanup EXIT
mkdir -p "$work/bin" "$work/Qwen"
ln -s "$model_dir" "$work/Qwen/Qwen2.5-7B-Instruct"
export PATH="$work/bin:$PATH"
export PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export AGENT_GPU="$CUDA_VISIBLE_DEVICES" AGENT_PORT="$port" AGENT_BACKEND="$backend"
export AGENT_AUDIT_PLUGIN="$task_dir/audit_worker.py"
export AGENT_AUDIT_OUTPUT="$evidence_dir/worker.jsonl"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$work/triton}"
if [[ $backend == jittor ]]; then
    export JITTOR_TORCH_SHIM=1 JT_BACKEND=cuda JT_USE_CUDA=1 JITTOR_VLLM_EXPERIMENTAL_ENGINE=1
    export VLLM_PLUGINS=jittor_vllm_runtime_guard VLLM_USE_FLASHINFER_SAMPLER=0
    export VLLM_ENABLE_V1_MULTIPROCESSING=1 VLLM_USE_V2_MODEL_RUNNER=0
    export TVM_FFI_DISABLE_TORCH_C_DLPACK=1
    python -m jittor.compat.shim.deploy --target "$work/shim"
    export PYTHONPATH="$work/shim:$PYTHONPATH"
    : > "$AGENT_AUDIT_OUTPUT"
else
    export JITTOR_TORCH_SHIM=0
fi

cat > "$work/bin/swift" <<'CLI'
#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="$AGENT_GPU"
flags=(--host 127.0.0.1 --port "$AGENT_PORT")
if [[ $AGENT_BACKEND == jittor ]]; then
    flags+=(--vllm_enforce_eager true --vllm_max_num_seqs 1
        --vllm_engine_kwargs '{"compilation_config":{"mode":0},"attention_config":{"backend":"TRITON_ATTN"},"max_num_batched_tokens":2048,"enable_chunked_prefill":true,"enable_prefix_caching":false,"async_scheduling":false,"kv_cache_memory_bytes":1946157056,"worker_extension_cls":"jittor_vllm.worker.RuntimeEvidenceExtension"}'
        --external_plugins "$AGENT_AUDIT_PLUGIN")
fi
exec python -m swift.cli.main "$@" "${flags[@]}"
CLI
chmod +x "$work/bin/swift"
cd "$work"
export AGENT_EXPECT_BACKEND="$backend"
python - <<'PY' > "$evidence_dir/runtime.txt"
import os

import torch
import vllm

assert torch.cuda.device_count() == 1
value = torch.arange(5, device='cuda')
assert value.sum().item() == 10
if os.environ['AGENT_EXPECT_BACKEND'] == 'jittor':
    import jittor
    assert isinstance(value, jittor.Var)
else:
    assert value.__class__.__module__.startswith('torch')
print(torch.__version__, vllm.__version__, torch.cuda.get_device_name(0))
PY
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv -l 1 > "$evidence_dir/gpu-samples.csv" &
sampler=$!
setsid bash "$upstream/server.sh" > "$evidence_dir/server.log" 2>&1 &
server=$!
base_url="http://127.0.0.1:$port/v1"
ready=0
for ((attempt=0; attempt<480; attempt++)); do
    kill -0 "$server"
    if curl -fsS --max-time 2 "$base_url/models" > "$evidence_dir/models.json" 2>/dev/null; then
        ready=1
        break
    fi
    sleep 2
done
[[ $ready == 1 ]]
python "$task_dir/client.py" "$base_url" "$upstream/client.py" > "$evidence_dir/roundtrip.json"
if [[ $backend == jittor ]]; then
    python - "$AGENT_AUDIT_OUTPUT" <<'PY'
import json
import sys

with open(sys.argv[1]) as file:
    rows = [json.loads(line) for line in file]
assert [row['stream'] for row in rows] == [False, False, True, True], rows
assert len({row['pid'] for row in rows}) == 1, rows
PY
fi
printf 'passed\n' > "$evidence_dir/result.txt"
