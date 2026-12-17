# B-group InternVL2 vision-template original validation

[Bilingual evidence and acceptance scope](../support/evidence/b-internvl2-original-cuda-20261208.en.md) · [Deduplicated acceptance counts](validation.en.md#fully-accepted-unit-tests)

The pinned `tests/test_align/test_template/test_vision.py::test_internvl2` from ff512877 passed the original official pytest on one RTX 4090 for each of independent native PyTorch and the Jittor repair branch. The original model, cat image, four inference calls, and repeated same-backend response assertion were retained. L1 passes for this exact node; no cross-backend tensor L2 or default-install support is claimed. L3/L4 are inapplicable to the original. Earlier failures and raw logs remain private.
