# CUDA L1 · 318900.0

[tests/deploy/test_dataset.py::test_lmdeploy](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_dataset.py#L40)

Jittor 2.0.2 and LMDeploy 0.7.1 with TurboMind ran the upstream case on one RTX 4090 on qh04. JUnit recorded one pass with no failures, errors or skips. Slurm exited 0:0 after 00:08:57. Sampled peak memory was 22373 MiB. All 1,000 generation requests returned HTTP 200 with choices. The first choice had empty or missing content in 558 responses. The native receipt lacks this count. Both runs logged 154,531 prompt tokens. Native generated 28,589 tokens and Jittor generated 27,841.

The run used the [native 311470.0 configuration and input checks](lmdeploy-dataset-inputs-311470.json), including a KV cache fraction of 0.5 and unrestricted tuning. Fallback counts were zero before and after the parent test and at server startup. The server exit count was unavailable. This functional check leaves loaded weights and per-token scores unverified.

Qwen/Qwen2-7B-Instruct · 39693e977abe9d530648468641ad032a02ba93f7

SHA-256

- test_dataset.py `f163a546b336949f9147c82961a6289124ea1a8e357339eb9f3028ed9d2a82bc`
- child `7969f7b8fd1923169fed80c7706bc9193072e2f14a1bc03b6254bcd21ff68b0a`
- receipt.json `31695db08186352248ad134ec5a4fc95c8b6d84dec896fbf47fd66bc5487ef7d`
- official.xml `794e558e998c3b009186e81fea7bfd32e9d5538f63cf4e9d437cfb07fb58a4f1`
- raw.log `7ae8c6a59f4958a934b79b1a601a20d84f5806100240e10f9548998c3a35d467`
- samples.csv `259597d50d9cd049996290cda663aa96efab003a8a36a1c26b2a8f18dc339b66`
