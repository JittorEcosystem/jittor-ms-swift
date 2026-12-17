# Group F GLM-edge-v original vision test

Pinned upstream `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`; official node `tests/test_align/test_template/test_vision.py::test_glm_edge_v`. The original test file SHA-256 is `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`; the original `cat.png` SHA-256 is `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`. The model, input, and assertion are unchanged.

| Stage | Original result | Actual resources |
|---|---|---|
| Independent native PyTorch L1 | Step `254578.0`, cscg-qh10, Slurm COMPLETED 0:0, JUnit 1 passed | One RTX 4090, physical GPU6, peak allocated 4,274,077,696 B |
| Jittor L2 | Step `254700.0`, cscg-qh10, Slurm COMPLETED 0:0, JUnit 1 passed | One RTX 4090, physical GPU7, peak allocated 4,423,791,616 B |

Original JUnit files, device receipts, logs, and media verification remain with the Group F worker. The recorded runtime uses private compatibility adaptations for the pinned GLM-edge weights, processor, and cache interfaces under Transformers 5.13; this result covers only that environment and the original test, not a default installation. The node had not been counted in the public L1/L2 or full acceptance inventory, so each is counted once by node ID here. The original test has no training path or performance threshold; L3/L4 do not apply.

[中文](f-glm-edge-v-original-cuda-20261213.md)
