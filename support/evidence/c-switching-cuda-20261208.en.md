# Multi-adapter switching: original CUDA functional pass

[中文](c-switching-cuda-20261208.md) · [English](c-switching-cuda-20261208.en.md)

Independent native PyTorch 247100.6 is reused; Jittor 248811.3 passes setup/call/teardown on qh04, with one RTX 4090 per Step. Both execute the two original allclose assertions at lines 475 and 482 on cuda:0, and candidate fallback stays zero. Original models, precision, initialization, assertions, adapter switching and meta offload are preserved. Only model/input/adapter device placement is explicit.

Actual candidate source is 0de4584ce2be7d824ab7494333fec8ecfdf5f335; declared recipe source is 2656f4954c50a72e751c86ab014083036d97bcd0. This is bounded L1 functional evidence. Raw logits are retained, but independent cross-backend L2 is not yet claimed. The original has no loss/backward/optimizer or performance threshold. The optional USE_UNIQUE_THREAD=0 branch was not run; this covers the default thread scope. Runtime PR3 remains Draft and default-pin acceptance remains open. The C goal is unfinished.

`tests/tuners/test_swift_base.py::TestSwift::test_swift_multiple_adapters_switching`

[Evidence / 证据](c-switching-cuda-20261208.json) · [CUDA fixture](../../tools/unit_swift_switching_cuda/run_gpu_fixture.py).
