# Group F LLaVA-OneVision-HF original vision test

Pinned upstream `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`; official node `tests/test_align/test_template/test_vision.py::test_llava_onevision_hf`. The original test file SHA-256 is `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`. The input, configuration, and assertion are unchanged.

| Stage | Original result | Actual resources | Scope |
|---|---|---|---|
| Independent native PyTorch L1 | Step `248096.0`, cscg-qh07, Slurm COMPLETED 0:0, JUnit 1 passed | One RTX 4090, physical GPU0, peak allocated 2,132,748,800 B | Existing L1 retained without counting again |
| Jittor L2 | Step `250872.0`, cscg-qh13, Slurm COMPLETED 0:0, JUnit 1 passed | One RTX 4090, physical GPU2, peak allocated 2,218,848,768 B | Original assertion passed; original test and helper function ASTs verified |

Original JUnit files, device receipts, logs, and asset verification remain with the Group F worker. The existing [public L1 evidence](f-vision-cuda-20261209.md) remains valid. This update adds only this node's L2 and full acceptance without counting L1 twice. The original test has no training or performance threshold, so L3/L4 do not apply. The result covers only the recorded pinned source, assets, input, and private runtime, not a default installation.

[中文](f-llava-onevision-hf-original-cuda-20261213.md)
