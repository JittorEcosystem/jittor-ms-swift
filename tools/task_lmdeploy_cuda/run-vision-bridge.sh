#!/usr/bin/env bash
set -euo pipefail

# Launch with the isolated native PyTorch/LMDeploy 0.8.0 environment activated.
# Set the Jittor interpreter, module paths and CUDA library paths for the worker.
: "${LMDEPLOY_VISION_BRIDGE_PYTHON:?Set the Jittor Python executable}"
: "${LMDEPLOY_JITTOR_PYTHONPATH:?Set the Jittor worker module paths}"
: "${LMDEPLOY_JITTOR_LIBRARIES:?Set the Jittor worker CUDA library paths}"

tools_dir=$(cd "$(dirname "$0")" && pwd -P)
export PYTHONPATH="$tools_dir${PYTHONPATH:+:$PYTHONPATH}"
export LMDEPLOY_VISION_BRIDGE_PYTHON LMDEPLOY_JITTOR_PYTHONPATH LMDEPLOY_JITTOR_LIBRARIES
export backend_fallback=error async_execution=0 auto_flush_ops=0 auto_graph_replay=0 use_sfrl_allocator=0
export JITTOR_TORCH_CUDA_EMPTY_CACHE=gc
exec bash "$tools_dir/run-official.sh" "$1" mllm_tp "$2"
