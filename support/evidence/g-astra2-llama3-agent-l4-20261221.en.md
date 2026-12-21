# LLM-Research/Llama-3.2-3B-Instruct · Paired CUDA inference · L4

`tests/test_align/test_template/test_agent.py::test_llama3` · `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`

PyTorch 2.11.0+cu130 · `287183.0` · Jittor 2.0.2 · `287183.0` · cscg-qh04 · 1 × RTX 4090 · Transformers 4.48.3

The two processes used the same GPU in one step. Each request used seed 42 and a fresh deep copy. CUDA synchronization bracketed inference. After two warmups we measured five calls and used their median time and maximum framework allocation. All reply hashes matched L2. The official assertions passed on both sides.

| Template / call | Native s | Jittor s | Time ratio | Native bytes | Jittor bytes | Peak ratio |
|---|---:|---:|---:|---:|---:|---:|
| swift 1 | 0.518962 | 0.847118 | 1.632331 | 6489715200 | 6480727040 | 0.998615 |
| swift 2 | 1.550783 | 2.534402 | 1.634272 | 6501703680 | 6495672832 | 0.999072 |

Latency and peak ratios met the 3× and 2× limits. FlashAttention recorded 20384 hits, zero misses and zero backend fallbacks. The extension hashes were unchanged. This result covers the L2 input and private dependency fixes only. It adds no default configuration or full acceptance claim.

[L1](g-agent-l1-20261217.en.md) · [L2](g-astra2-llama3-agent-l2-20261221.en.md) · [JSON](g-astra2-llama3-agent-l4-20261221.json)
