# B-group OpenCompass ARC-c original validation

[Bilingual evidence and acceptance boundary](../support/evidence/b-eval-llm-original-cuda-20261208.md) · [Deduplicated acceptance counts](validation.en.md#fully-accepted-unit-tests)

The pinned ff512877 node `tests/eval/test_eval.py::test_eval_llm` passed its official pytest on independent native PyTorch and the Jittor repair branch, each using one actual RTX 4090. The original model, transformers/OpenCompass backends and ten ARC-c samples were retained. Each run saved ten nonempty predictions and ten successful API responses; both reported 80% accuracy. The spawned Jittor model service's actual modules, device and loaded core were recorded. L1 execution and the bounded original task results pass for this exact node. No tensor L2, full-dataset quality or other installed-version result is claimed; the original L3/L4 are inapplicable. Earlier failures and raw logs remain private.
