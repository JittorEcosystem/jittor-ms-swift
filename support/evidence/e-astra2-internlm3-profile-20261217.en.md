# InternLM3 profile validation

`tests/test_align/test_template/test_llm.py::test_internlm3` · `Shanghai_AI_Laboratory/internlm3-8b-instruct` · [Profile code 28309255](https://github.com/JittorEcosystem/jittor-ms-swift/commit/283092559239e053398d51c3ed0dc051b541c102)

Jittor passed Step 274404.0 on one RTX 4090 at cscg-qh04 with a sampled peak of 19568 MiB. Verification covered 15 model files, device isolation and zero fallback. The official test, assertions and Swift files on disk were unchanged. Restored the LossKwargs annotation required by remote code. In 274295.0 the first prompts contained 11 and 108 tokens. The tokenizer disables the default system prompt but the original registration inherited the InternLM2 prompt. This profile registers a separate ChatML template for InternLM3 through Swift and preserves explicit system messages. Second-turn replies matched exactly.

Native PyTorch 253709.0 is a historical reference only. This functional result is separate from the pinned, numerical and performance counts. See [evidence](e-astra2-internlm3-profile-20261217.json).
