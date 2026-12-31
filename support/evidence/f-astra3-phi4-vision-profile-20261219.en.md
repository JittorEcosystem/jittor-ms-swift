# Phi-4-multimodal-instruct configuration check

`tests/test_align/test_template/test_vision.py::test_phi4_vision` · [e23d42623](https://github.com/King-Wood-Shen/jittor/commit/e23d4262375d2dced2e890a0e9f86bb59a0b93fc) · [JSON](f-astra3-phi4-vision-profile-20261219.json)

Native step 276767.0 and Jittor step 278044.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.46.3. Sampled Jittor memory peaked at 12,920 MiB with zero fallbacks.

The complete image description and the audio transcript “今天天气真好呀” passed the original assertions. This profile supports multi-head attention and meta initialization and corrects device placement for internal nonzero index concatenation and scalar masked writes. The BF16 FlashAttention build includes the 96-wide kernel needed by 72-wide vision heads. Earlier device errors and the cold-cache timeout are preserved. The official test ran in 47.23 seconds with a warm cache.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 review

Full image caption and audio transcription. Logged replies matched across backends. Count this profile once for the original test. Earlier records remain above. No model L2, training or performance credit. [Paired receipts and reply digests](vision-pairs-20261231.json)
