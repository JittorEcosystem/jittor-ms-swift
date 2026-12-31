# CodeGeeX4 repaired configuration

## CUDA v2 · scoped template acceptance

[Pinned test receipts](codegeex4-312409.json) cover native 312408.0 and candidate 312409.0 on qh04, each with one 4090. Both used the Transformers 4.56.2 legacy cache adapter. The candidate used prebuilt FlashAttention and a tokenizer annotation fix. Both JUnit results passed with zero candidate fallbacks. All four inputs matched. Both default runs greeted the user and requested an image description since no file was attached. Both Jinja runs greeted the user and explained HTML image markup with an img example. Their final sentence reached the 128-token limit mid-word. The test calls both templates without asserting equality between templates.

Scope covers both two-turn template flows. Wording diverged at token 8 of the second default response. The rotary frequency buffer differed among 284 state entries. Both runs checked scores for finiteness at every step. The separate score comparison remains failed. The test has no training, recovery or performance requirement. This adds functional credit only, with no numerical L2 pass.

## Earlier records

`tests/test_align/test_template/test_llm.py::test_codegeex4` · `ZhipuAI/codegeex4-all-9b` · [396f21ce](https://github.com/JittorEcosystem/jittor-ms-swift/commit/396f21ce42e31559d08261745b555b873b08f2f5)

The Transformers 4.56.2 fixture resolves the tokenizer TensorType annotation, supports the legacy generation cache and preserves the GLM rotary cache dtype. Step 274521.0 timed out under a shared 14-minute compilation and inference limit. The new outer limit was 24 minutes and pytest took 533.83 seconds. The original test ran both default and Jinja templates without an equality assertion.

Candidate step 275342.0 used one RTX 4090 on cscg-qh04 with a sampled peak of 18564 MiB. The run verified 18 files, passed one JUnit case and recorded zero fallbacks. Native step 253960.0 is historical context only. This separate configuration leaves pinned, numerical and performance counts unchanged. See the [device and file receipts](e-astra2-codegeex4-profile-20261218.json).
