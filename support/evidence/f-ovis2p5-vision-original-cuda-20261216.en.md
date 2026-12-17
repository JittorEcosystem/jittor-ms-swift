# Group F Ovis2.5 original vision test

Pinned upstream `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`, official node `tests/test_align/test_template/test_vision.py::test_ovis2_5`. The original `cat.png` has SHA-256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`; the pinned model revision is `393c932b2a03e28eb9aaa503e3c4ab3ad384d958`. The original prompt and assertion were preserved.

| Stage | Original test result | Actual resources |
|---|---|---|
| Independent native PyTorch L1 | Step `270066.0`, cscg-qh06, Slurm COMPLETED 0:0, JUnit 1 passed | One RTX 4090, physical GPU0, peak allocated 5,541,783,040 B |
| Jittor L2 | Step `270344.0`, cscg-qh06, Slurm COMPLETED 0:0, JUnit 1 passed, MaxRSS 16,062,944 KiB | One RTX 4090, physical GPU0, peak allocated 5,458,369,536 B |

The original test performs vision inference and prints the output. It has no training path or explicit performance threshold, so L3/L4 do not apply. Original JUnit reports, runtime device receipts, and logs remain in the Group F worker. Jittor used its task-private `torch` shim. Acceptance covers only the pinned source, media, model, and recorded runtime.

[中文](f-ovis2p5-vision-original-cuda-20261216.md)
