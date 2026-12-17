# Group F InternVL2.5-2B original video test

Pinned upstream `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`; official node `tests/test_align/test_template/test_video.py::test_internvl2_5`. The original `baby.mp4` SHA-256 is `fc6562a172eb9cb3c760a3c9992349c1faa2c793c112b7b9e50bd5cb17c2164d`. The original `OpenGVLab/InternVL2_5-2B` model, both template calls, and test assertions are unchanged.

| Stage | Original result | Actual resources |
|---|---|---|
| Independent native PyTorch L1 | Step `254017.0`, cscg-qh17, Slurm COMPLETED 0:0, JUnit 1 passed | One RTX 4090, physical GPU4, peak allocated 6,978,696,704 B |
| Jittor L2 | Step `254204.0`, cscg-qh17, Slurm COMPLETED 0:0, JUnit 1 passed | One RTX 4090, physical GPU7, peak allocated 7,530,450,944 B |

Original JUnit files, device receipts, and logs remain with the Group F worker. This node ID was absent from public L1, L2, and full acceptance inventories; each is counted once here. The original test calls `_infer_model` twice and has no training path or explicit performance threshold, so L3/L4 do not apply. Acceptance covers only the pinned source, original video, model, and recorded private runtime.

[中文](f-internvl2p5-video-original-cuda-20261213.md)
