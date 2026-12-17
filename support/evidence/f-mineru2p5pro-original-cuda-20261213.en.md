# Group F MinerU2.5 Pro original vision test

Pinned upstream `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`; official node `tests/test_align/test_template/test_vision.py::test_mineru2_5_pro`. The original `ocr.png` SHA-256 is `a97f145cb72209768efafc67d894531f7494d91a34752b9c2856f191085b8a69`. The original `OpenDataLab/MinerU2.5-Pro-2604-1.2B` model, input, and test assertion are unchanged.

| Stage | Original result | Actual resources |
|---|---|---|
| Independent native PyTorch L1 | Step `254376.0`, cscg-qh13, Slurm COMPLETED 0:0, JUnit 1 passed | One RTX 4090, physical GPU4, peak allocated 2,694,098,944 B |
| Jittor L2 | Step `254381.0`, cscg-qh06, Slurm COMPLETED 0:0, JUnit 1 passed | One RTX 4090, physical GPU6, peak allocated 3,583,087,616 B |

Original JUnit files, device receipts, and logs remain with the Group F worker. The public inventory already counted this node's L1 and full-node acceptance; this update adds L2 only, without incrementing L1 or the full-node count. The original test performs image inference and prints the result, with no training path or performance threshold; L3/L4 do not apply. Acceptance covers only the pinned source, original image, model, and recorded private runtime.

[中文](f-mineru2p5pro-original-cuda-20261213.md)
