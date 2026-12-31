# llava-v1.6-mistral-7b configuration check

`tests/test_align/test_template/test_vision.py::test_llava` · [cdd3e5ea4](https://github.com/King-Wood-Shen/jittor/commit/cdd3e5ea42041be8defa3843de962fd6d3e65a54) · [JSON](f-astra3-llava-next-profile-20261218.json)

Native step 276932.0 and Jittor step 277314.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.48.3. Sampled Jittor memory peaked at 15,838 MiB with zero fallbacks.

Jittor cdd3e5ea4 loads local parameters and reports prefixed missing and unexpected keys to the caller. Public strict loading checks remain intact. The run used native CUDA SDPA with the optional FlashAttention extension disabled. Both runs used LLaVA-NeXT bce12e479 and the same CLIP tower. Native and Jittor reported 393 and 290 warnings respectively, including no-op copies to meta parameters. Logged greeting and image replies matched. The official inference-only node has no text assertion or Jinja switch. This result does not establish correct loading of every vision tower weight.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 review

Image follow-up described a kitten without an equality assertion. Logged replies matched across backends. Count this profile once for the original test. Earlier records remain above. No model L2, training or performance credit. [Paired receipts and reply digests](vision-pairs-20261231.json)
