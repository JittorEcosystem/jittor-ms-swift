# Group F PaddleOCR-VL original OCR test

Pinned upstream `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`; official node `tests/test_align/test_template/test_vision.py::test_paddle_ocr`. The original test file SHA-256 is `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`. The original `ocr.png` SHA-256 is `a97f145cb72209768efafc67d894531f7494d91a34752b9c2856f191085b8a69`. The original 1024-token configuration and full OCR text assertion are unchanged.

| Stage | Original result | Actual resources |
|---|---|---|
| Independent native PyTorch L1 | Step `254477.0`, cscg-qh10, Slurm COMPLETED 0:0, JUnit 1 passed | One RTX 4090, physical GPU3, peak allocated 2,181,094,912 B |
| Jittor L2 | Step `254486.0`, cscg-qh10, Slurm COMPLETED 0:0, JUnit 1 passed | One RTX 4090, physical GPU3, peak allocated 2,178,837,504 B |

Original JUnit files, device receipts, logs, media SHA, and asset verification remain with the Group F worker. This node had not been counted in the public L1/L2 or full acceptance inventory; this update counts each stage once by node ID. The original test has no training, optimizer, or performance threshold, so L3/L4 do not apply. The result covers only the pinned source, assets, input, and recorded private runtime, not a default installation.

[中文](f-paddle-ocr-original-cuda-20261213.md)
