# MiniCPM-V 4.6 · Configured CUDA L4 on the same GPU

`tests/test_align/test_template/test_vision.py::test_minicpmv4_6` · MS-Swift `ff512877`

PyTorch 2.13.0+cu130 `291439.0` · Jittor `291439.1` · cscg-qh04 · 1 × RTX 4090 · Transformers 5.7.0

Both backends passed the original assertion. Each request was copied and seeded with 42. CUDA was synchronized before and after inference. Each template ran twice for warmup and five times for measurement. The table reports median latency and the highest framework allocation peak. All 28 replies matched the L2 reference. The candidate reused a TorchVision process with no visible GPU. Timings included every image transfer and resize. After timing, all 28 resized outputs matched the original one-shot process byte for byte.

| Template | Native s | Candidate s | Latency ratio | Native bytes | Candidate bytes | Peak ratio |
|---|---:|---:|---:|---:|---:|---:|
| swift | 3.773659 | 8.628018 | 2.286380 | 2746619904 | 2737868800 | 0.996814 |
| jinja | 3.598397 | 8.591262 | 2.387525 | 2746619904 | 2737868800 | 0.996814 |

Both templates met the 3× latency and 2× peak limits. The candidate recorded zero backend fallbacks and unchanged extension hashes. This covers only the L2 image request and isolated configuration. Default installations and cold starts are outside the scope.

[L2](f-astra2-minicpmv46-l2-20261223.en.md) · [JSON](f-astra2-minicpmv46-l4-20261223.json) · [CUDA replay](https://github.com/JittorEcosystem/jittor-ms-swift/tree/e4ee5fc16fce4ee6e415d1b14c2068799bbbdd6d/support/replay/astra2_minicpmv46)
