# AI-ModelScope/Skywork-o1-Open-Llama-3.1-8B · Paired CUDA inference · L4

`tests/test_align/test_template/test_llm.py::test_skywork_o1` · `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`

PyTorch 2.13.0+cu130 · `287175.0` → Jittor 2.0.2 · `287175.1` · cscg-qh04 · 1 × RTX 4090 · Transformers 4.51.3

The same GPU ran both steps. Each request used seed 42 and a fresh deep copy. CUDA synchronization bracketed inference. After two warmups we measured five calls and used their median time and maximum framework allocation. All reply hashes matched L2. The official assertions passed on both sides.

| Template / call | Native s | Jittor s | Time ratio | Native bytes | Jittor bytes | Peak ratio |
|---|---:|---:|---:|---:|---:|---:|
| swift 1 | 3.021442 | 5.117125 | 1.693604 | 16112252416 | 16108163584 | 0.999746 |

Latency and peak ratios met the 3× and 2× limits. FlashAttention recorded 28672 hits, zero misses and zero backend fallbacks. The extension hashes were unchanged. This result covers the L2 input and private dependency fixes only. It adds no default configuration or full acceptance claim.

[L1](a-astra2-skywork-o1-20261221.en.md) · [L2](a-astra2-skywork-o1-20261221.en.md) · [JSON](a-astra2-skywork-o1-l4-20261221.json)
