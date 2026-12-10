# Group B InternVL2.5-1B-MPO: original L1 validation

[Evidence and full scope](../support/evidence/b-internvl25-mpo-original-l1-20261210.en.md) · [Public fields](../support/evidence/b-internvl25-mpo-original-l1-20261210.json) · [Deduplicated acceptance totals](validation.en.md#fully-accepted-unit-tests)

Candidate `254192.2` passed the unchanged ff512877 official node `tests/test_align/test_template/test_vision.py::test_internvl2_5_mpo` on one RTX 4090: 1 passed, 0 skipped; both original English and image-Chinese fixed golds passed exactly. All 637 BF16 parameter tensors matched the exact original checkpoint, with Transformers 4.46.3. Source bytes, unchanged C617 core and fallback=0 were checked after pytest.

**Job and Step remain FAILED** because post-pytest UUID receipt collection raised `AttributeError` for `_DeviceProps.uuid`. Original `runtime-end.json` was not written or recreated. Separately derived verification checks all 32 raw-archive hashes, JUnit and sacct Step; it does not turn the Job into a success. Native `248957.0` passed English but failed the image-Chinese fixed gold, so Native full-original success and paired L2 are not claimed.

The candidate is unpublished repaired Git tree `3305bc2b8ef8102f28b56e3ba0fce49e5db7f8fa`, not an installable commit; product source changed, with no runtime mathematical replacement. Default installation is not certified. L2 remains unaccepted; L3/L4 are inapplicable to the pinned source. Only CUDA L1 increases by one; whole-node acceptance and `aggregate_full` remain unchanged. Raw evidence stays outside the repository. [中文](validation-b-internvl25-mpo-l1-20261210.md).
