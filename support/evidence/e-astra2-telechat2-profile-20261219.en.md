# TeleChat2 repaired profile

`tests/test_align/test_template/test_llm.py::test_telechat2` · `TeleAI/TeleChat2-7B-32K` · [758cf0c](https://github.com/JittorEcosystem/jittor-ms-swift/commit/758cf0cf48fe19f177bf03295c9059f5e5772c76)

Native step 254126.0 used a repaired loader and moved test imports. The candidate retained the ff512877 test file, registered TeleChatLoader and forwarded model_kwargs using the base signature. Both template paths used the original system message and passed the reply equality assertion.

Candidate step 279415.0 ran on one RTX 4090 on cscg-qh04. It verified 13 model files and sampled a peak of 17408 MiB. One JUnit test passed with zero backend fallbacks. The 21 input and 9 generated tokens matched across paths. Layer probes read back tensors and introduced synchronization. An extra prefill trace on the second path contained nonfinite values. Step 279370.0 without layer probes failed reply equality. Numerical stability remains unresolved. This instrumented repaired profile leaves pinned, numerical and performance counts unchanged. See [device and file evidence](e-astra2-telechat2-profile-20261219.json).
