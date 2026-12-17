# Group F Ovis2.5 original video test

Pinned upstream `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`; official node `tests/test_align/test_template/test_video.py::test_ovis2_5`. The original `baby.mp4` SHA-256 is `fc6562a172eb9cb3c760a3c9992349c1faa2c793c112b7b9e50bd5cb17c2164d`. The original `AIDC-AI/Ovis2.5-2B` model, video, prompt, and test assertion are unchanged.

| Stage | Original result | Actual resources |
|---|---|---|
| Independent native PyTorch L1 | Step `254041.0`, cscg-qh17, Slurm COMPLETED 0:0, JUnit 1 passed | One RTX 4090, physical GPU7, peak allocated 6,348,067,328 B |
| Jittor L2 | Step `254419.0`, cscg-qh13, Slurm COMPLETED 0:0, JUnit 1 passed | One RTX 4090, physical GPU0, peak allocated 6,070,953,984 B |

Original JUnit files, device receipts, and logs remain with the Group F worker. The public inventory already counted this node's L1 and full-node acceptance; this update adds L2 only, without incrementing L1 or the full-node count. The original test performs video inference and prints the result, with no training path or performance threshold; L3/L4 do not apply. Acceptance covers only the pinned source, original video, model, and recorded private runtime.

[中文](f-ovis2p5-video-original-cuda-20261213.md)
