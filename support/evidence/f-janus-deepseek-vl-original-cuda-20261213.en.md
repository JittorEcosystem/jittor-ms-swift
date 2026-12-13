# Group F DeepSeek-VL / Janus original vision test

Pinned upstream `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`; official node `tests/test_align/test_template/test_vision.py::test_deepseek_vl`. The original test file SHA-256 is `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`. The image, 128-token configuration, and assertion are unchanged.

| Stage | Original result | Actual resources | Scope |
|---|---|---|---|
| Independent native PyTorch L1 | Step `251135.0`, cscg-qh10, Slurm COMPLETED 0:0, JUnit 1 passed | One RTX 4090, physical GPU6, peak allocated 4,373,190,656 B | Native reference; L1 was previously counted and is not counted again |
| Jittor L2 | Step `251364.0`, cscg-qh06, Slurm COMPLETED 0:0, JUnit 1 passed | One RTX 4090, physical GPU1, peak allocated 4,489,669,120 B | Original assertion passed after a private PIL bicubic resize compatibility repair; the original image output is byte identical to native |

Original JUnit files, runtime device receipts, logs, and SHA checks for eight model files remain with the Group F worker. The existing [public L1 evidence](f-vision-cuda-20261209.en.md) remains valid. This update adds only this node's L2 and full acceptance, without counting L1 twice. The original test has no training or performance threshold, so L3/L4 do not apply. The private compatibility runtime does not certify a default installation.

[中文](f-janus-deepseek-vl-original-cuda-20261213.md)
