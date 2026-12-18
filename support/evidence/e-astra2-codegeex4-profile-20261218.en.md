# CodeGeeX4 repaired configuration

`tests/test_align/test_template/test_llm.py::test_codegeex4` · `ZhipuAI/codegeex4-all-9b` · [396f21ce](https://github.com/JittorEcosystem/jittor-ms-swift/commit/396f21ce42e31559d08261745b555b873b08f2f5)

The Transformers 4.56.2 fixture resolves the tokenizer TensorType annotation, supports the legacy generation cache and preserves the GLM rotary cache dtype. Step 274521.0 timed out under a shared 14-minute compilation and inference limit. The new outer limit was 24 minutes and pytest took 533.83 seconds. The original test ran both default and Jinja templates without an equality assertion.

Candidate step 275342.0 used one RTX 4090 on cscg-qh04 with a sampled peak of 18564 MiB. The run verified 18 files, passed one JUnit case and recorded zero fallbacks. Native step 253960.0 is historical context only. This separate configuration leaves pinned, numerical and performance counts unchanged. See the [device and file receipts](e-astra2-codegeex4-profile-20261218.json).
