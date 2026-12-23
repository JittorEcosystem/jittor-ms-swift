# mistralai/Ministral-3-8B-Reasoning-2512 · Paired CUDA inference · L4

`tests/test_align/test_template/test_vision.py::test_mistral_2512_thinking` · `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`

PyTorch 2.13.0+cu130 · `292585.0` → Jittor (torch API 2.0.2) · `292585.1` · cscg-qh04 · 1 × RTX 4090 · Transformers 5.7.0

The same GPU ran both steps. Each request used seed 42 and a fresh deep copy. CUDA synchronization bracketed inference. After two warmups we measured five calls and used their median time and maximum framework allocation. All reply hashes matched L2. The official assertions passed on both sides.

| Template / call | Native s | Jittor s | Time ratio | Native bytes | Jittor bytes | Peak ratio |
|---|---:|---:|---:|---:|---:|---:|
| swift 1 | 6.742383 | 9.502381 | 1.409351 | 18159109632 | 18092549632 | 0.996335 |
| jinja 2 | 6.588242 | 9.467382 | 1.437012 | 18159109632 | 18092549632 | 0.996335 |

Latency and peak ratios met the 3× and 2× limits. FlashAttention recorded 60928 hits, zero misses and zero backend fallbacks. The extension hashes were unchanged. This result covers the L2 input and private dependency fixes only. It adds no default configuration or full acceptance claim.

[L1](b-astra2-ministral-reasoning-20261220.en.md) · [L2](b-astra2-ministral-reasoning-l2-20261223.en.md) · [JSON](b-astra2-ministral-reasoning-l4-20261223.json)
