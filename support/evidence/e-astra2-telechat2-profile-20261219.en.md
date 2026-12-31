# TeleChat2 repaired profile

## Pinned template test

[Native and candidate receipts](telechat2-native-324246.json) · 324246.0 (cscg-qh04) / 318125.0 (cscg-qh17). Each used one RTX 4090. Both passed the original Swift and Jinja response equality assertion with zero candidate fallbacks. With the documented loader repair, both backends used 21 prompt tokens and generated the same nine tokens for a Chinese greeting with both templates. The separate FP16 comparison of 318177.0 and 318178.0 exceeded tolerance. The ordered reduction variant also failed L2. The test checks text equality and has no training, recovery or performance requirement. Only template functionality is credited. Numerical and performance counts are unchanged.

## Earlier records

`tests/test_align/test_template/test_llm.py::test_telechat2` · `TeleAI/TeleChat2-7B-32K` · [758cf0c](https://github.com/JittorEcosystem/jittor-ms-swift/commit/758cf0cf48fe19f177bf03295c9059f5e5772c76)

Native step 254126.0 used a repaired loader and moved test imports. The candidate retained the ff512877 test file, registered TeleChatLoader and forwarded model_kwargs using the base signature. Both template paths used the original system message and passed the reply equality assertion.

Candidate step 279415.0 ran on one RTX 4090 on cscg-qh04. It verified 13 model files and sampled a peak of 17408 MiB. One JUnit test passed with zero backend fallbacks. The 21 input and 9 generated tokens matched across paths. Layer probes read back tensors and introduced synchronization. An extra prefill trace on the second path contained nonfinite values. Step 279370.0 without layer probes failed reply equality. Numerical stability remains unresolved. This instrumented repaired profile leaves pinned, numerical and performance counts unchanged. See [device and file evidence](e-astra2-telechat2-profile-20261219.json).
