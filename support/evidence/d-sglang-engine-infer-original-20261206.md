# D group SGLang original tests

At source revision `ff512877`, the unchanged official `tests/infer/test_sglang.py::test_engine` and `tests/infer/test_sglang.py::test_infer` each completed on one NVIDIA GeForce RTX 4090 with the frozen Qwen2.5 0.5B Instruct model. These were independent PyTorch/SGLang baseline runs. Both returned process success and one passing JUnit case; they do not establish a Jittor CUDA pass.

The engine test issued two batches of 20 requests. Its console printed ten responses, of which two contained nonempty generated text. The result supports the original assertions and those observed replies; it does not establish that every response was nonempty.

The interactive infer test used the frozen `Hello` then `exit` input and printed a nonempty generated reply before exit. Its original functional L1 side passed.

The separate official stream test still emitted an empty reply on its frozen original input, so it is excluded from the above functional conclusion. Reward model score alignment remains open. No model or official test body was changed for these results.
