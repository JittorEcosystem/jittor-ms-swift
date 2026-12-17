# InternLM-Chat-7B profile validation

`tests/test_align/test_template/test_llm.py::test_internlm` · `Shanghai_AI_Laboratory/internlm-chat-7b` · [Profile code e5d4ef5a](https://github.com/JittorEcosystem/jittor-ms-swift/commit/e5d4ef5aa99e06dee1eafed35928458f1bc0d7fd)

Jittor passed Step 274437.0 on one RTX 4090 at cscg-qh13 with a sampled peak of 16558 MiB. Verification covered 20 model files, device isolation and zero fallback. The official test, assertions and Swift files on disk were unchanged. Earlier attempts encountered an extra archive file, a missing generation interface and a rotary shape type error. The profile attaches Transformers GenerationMixin with tuple caches and unpacks four expand calls in memory for the hash-matched module. The original runs two turns with the default template only.

Native PyTorch 253519.0 is a historical reference only. This functional result is separate from the pinned, numerical and performance counts. See [evidence](e-astra2-internlm-chat7b-profile-20261217.json).
