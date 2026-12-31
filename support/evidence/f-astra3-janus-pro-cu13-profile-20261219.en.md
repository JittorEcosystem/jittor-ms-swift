# Janus-Pro-7B configuration check

`tests/test_align/test_template/test_vision.py::test_deepseek_janus` · [0bbd4a6df](https://github.com/King-Wood-Shen/jittor/commit/0bbd4a6df5eba30ec5ebd9acf9883808424f4898) · [JSON](f-astra3-janus-pro-cu13-profile-20261219.json)

Native step 278103.0 and Jittor step 278399.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.46.3. Sampled Jittor memory peaked at 15,282 MiB with zero fallbacks.

The official Janus-Pro-7B image, prompt and full text assertion are unchanged. Both runs use math SDPA. Jittor uses an isolated CUDA 13.0 toolchain and cuBLASLt 13.1.1. On identical first-layer QKV inputs in 278364.0, cuBLASLt 12.2.5 differed from the native output at 490024 elements, while 13.1.1 matched exactly. All three Jittor checks in 278394.0 matched.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 review

The [candidate snapshot](janus7-278399.json) matches the native revision and 14-file manifest. The native launcher on qh15 checked ff512877. On qh04 all 532 candidate Swift files matched the pin before and after the run. Both checked the test file and original image and used Janus 1daa72fa with single-GPU math SDPA. Both logs matched all 114 characters. Count the 7B caption test once. The 1B interaction and image generation are outside this result. Earlier probes and failures remain separate. Full layer scores for the final configuration were unavailable. No model L2, training or performance credit.
