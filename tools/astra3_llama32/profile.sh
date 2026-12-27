#!/bin/bash
# Source only in the isolated single-GPU Llama 3.2 parity worker before Python starts.
if [[ ${1:-} != tests/test_align/test_template/test_llm.py::test_llama ||
      ${2:-} != LLM-Research/Llama-3.2-1B-Instruct ||
      ${CUDA_VISIBLE_DEVICES:-} != 0 ||
      ${VLLM_PLUGINS:-} != jittor_vllm_runtime_guard ]]; then
    return 64
fi
export JT_AUTO_GRAPH_REPLAY=0
