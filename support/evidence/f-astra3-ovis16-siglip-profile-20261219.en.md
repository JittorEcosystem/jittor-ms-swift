# Ovis1.6-Llama3.2-3B configuration check

`tests/test_align/test_template/test_vision.py::test_ovis1_6_llama3` · [71d28bffd](https://github.com/King-Wood-Shen/jittor/commit/71d28bffd586870535fecd3cbac2b31726169cd6) · [JSON](f-astra3-ovis16-siglip-profile-20261219.json)

Native step 278205.0 and Jittor step 278902.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.46.3. Sampled Jittor memory peaked at 9,294 MiB with zero fallbacks.

This profile uses CUDA 13 and math SDPA. SigLIP BF16 layer normalization uses Welford reduction at width 1,152. The tanh approximation of GELU uses FP32 intermediate values and rounds the output to BF16. In 278591.0 the first GELU matched exactly, and 35 of 36 checkpoints matched, including all 27 vision blocks. In 278672.0, the token head projection matched. Normalization differed in 1,174 entries and visual tokens differed in 1,245 entries with a maximum absolute difference of about 7.63 × 10⁻⁶. The original model files, weights and assertions were preserved.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 review

Full 70-character default reply plus a Jinja run. Logged replies matched across backends. Count this profile once for the original test. Earlier records remain above. No model L2, training or performance credit. [Paired receipts and reply digests](vision-pairs-20261231.json)
