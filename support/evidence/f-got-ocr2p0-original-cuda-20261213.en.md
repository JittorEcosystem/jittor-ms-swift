# Group F GOT-OCR2.0 original vision test

Pinned upstream `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`; official node `tests/test_align/test_template/test_vision.py::test_got_ocr`. The original test file SHA-256 is `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`; the original `ocr.png` SHA-256 is `a97f145cb72209768efafc67d894531f7494d91a34752b9c2856f191085b8a69`. The model, input, and test assertion are unchanged.

| Stage | Original result | Actual resources |
|---|---|---|
| Independent native PyTorch L1 | Step `248053.0`, cscg-qh13, Slurm COMPLETED 0:0, JUnit 1 passed | One RTX 4090, physical GPU6, peak allocated 2,420,256,768 B |
| Jittor L2 | Step `254682.0`, cscg-qh07, Slurm COMPLETED 0:0, JUnit 1 passed | One RTX 4090, physical GPU5, peak allocated 1,958,517,248 B |

Original JUnit files, device receipts, logs, and media verification remain with the Group F worker. The node had not been counted in the public L1/L2 or full acceptance inventory, so each is counted once by node ID here. The original test has no training path or performance threshold; L3/L4 do not apply. The result covers only the pinned source, assets, input, and recorded private runtime, not a default installation.

[中文](f-got-ocr2p0-original-cuda-20261213.md)
