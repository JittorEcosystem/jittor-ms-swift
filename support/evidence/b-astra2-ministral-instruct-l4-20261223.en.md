# mistralai/Ministral-3-8B-Instruct-2512-BF16 · Paired CUDA inference · L4

`tests/test_align/test_template/test_vision.py::test_mistral_2512` · `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`

PyTorch 2.13.0+cu130 · `292605.0` → Jittor (torch API 2.0.2) · `292605.1` · cscg-qh04 · 1 × RTX 4090 · Transformers 5.7.0

The same GPU ran both steps. Each request used seed 42 and a fresh deep copy. CUDA synchronization bracketed inference. After two warmups we measured five calls and used their median time and maximum framework allocation. All reply hashes matched L2. The official assertions passed on both sides.

| Template / call | Native s | Jittor s | Time ratio | Native bytes | Jittor bytes | Peak ratio |
|---|---:|---:|---:|---:|---:|---:|
| swift 1 | 6.561396 | 9.702362 | 1.478704 | 18242165760 | 18148127232 | 0.994845 |

Latency and peak ratios met the 3× and 2× limits. FlashAttention recorded 30464 hits, zero misses and zero backend fallbacks. The extension hashes were unchanged. This result covers the L2 input and private dependency fixes only. It adds no default configuration or full acceptance claim.

[L1](b-astra2-ministral-instruct-20261220.en.md) · [L2](b-astra2-ministral-instruct-l2-20261223.en.md) · [JSON](b-astra2-ministral-instruct-l4-20261223.json)
