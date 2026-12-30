# OpenBMB/MiniCPM-V-4_5 · Paired CUDA inference · L4

`tests/test_align/test_template/test_vision.py::test_minicpmv4_5` · `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`

PyTorch 2.13.0+cu130 · `287145.0` → Jittor 2.0.2 · `287145.1` · cscg-qh04 · 1 × RTX 4090 · Transformers 4.51.3

The same GPU ran both steps. Each request used seed 42 and a fresh deep copy. CUDA synchronization bracketed inference. After two warmups we measured five calls and used their median time and maximum framework allocation. All reply hashes matched L2. The official assertions passed on both sides.

| Template / call | Native s | Jittor s | Time ratio | Native bytes | Jittor bytes | Peak ratio |
|---|---:|---:|---:|---:|---:|---:|
| swift 1 | 7.553562 | 8.678694 | 1.148954 | 18603672576 | 18462018560 | 0.992386 |
| jinja 2 | 7.730006 | 8.654579 | 1.119608 | 18603672576 | 18462018560 | 0.992386 |

Latency and peak ratios met the 3× and 2× limits. FlashAttention recorded 64512 hits, zero misses and zero backend fallbacks. The extension hashes were unchanged. This result covers the L2 input and private dependency fixes only. It adds no default configuration or full acceptance claim.

[L1](f-astra2-minicpmv45-image-20261219.en.md) · [L2](f-astra2-minicpmv45-l2-20261220.en.md) · [JSON](f-astra2-minicpmv45-l4-20261221.json)
