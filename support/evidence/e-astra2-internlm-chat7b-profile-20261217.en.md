# InternLM-Chat-7B profile validation

`tests/test_align/test_template/test_llm.py::test_internlm` · `Shanghai_AI_Laboratory/internlm-chat-7b` · [Profile code e5d4ef5a](https://github.com/JittorEcosystem/jittor-ms-swift/commit/e5d4ef5aa99e06dee1eafed35928458f1bc0d7fd)

Jittor passed Step 274437.0 on one RTX 4090 at cscg-qh13 with a sampled peak of 16558 MiB. Verification covered 20 model files, device isolation and zero fallback. The official test, assertions and Swift files on disk were unchanged. Earlier attempts encountered an extra archive file, a missing generation interface and a rotary shape type error. The profile attaches Transformers GenerationMixin with tuple caches and unpacks four expand calls in memory for the hash-matched module. The original runs two turns with the default template only.

[Historical pytest receipts](e-astra2-internlm-chat7b-profile-20261217.json) cover PyTorch 253519.0 and Jittor 274437.0. The native file moved imports and logger setup to module scope while preserving both the test and helper syntax trees. The candidate matched the pinned source digest. The original case exercises two turns with the default template and specifies no cross-backend numerical threshold.

[Supplemental capture](internlm-replies-327087.json) ran on one RTX 4090 on qh07 in 327087.0. Its 465 seconds include staging and both runs. Earlier native step 326916.0 failed on an empty dynamic cache. The capture selected legacy caching for the hash-matched native model to match the candidate profile. Separate processes used the same 20-file checkpoint, Transformers 4.56.2, FP16, temperature zero and a 128-token limit. Both greeted the user and requested more context for a placeholder without an image. Histories and replies matched. The candidate recorded zero fallback.

Acceptance covers the repaired template profile only. This case has no independent numerical, training, recovery or performance requirement. L2, L3 and L4 counts remain unchanged. The default configuration remains outside this result.
