# InternVL2-2B image question answering · configured CUDA L1

`tests/test_align/test_lmdeploy_vlm.py::test_internvl2` · MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `7e8d2c1a71517655fa20ac8642a62a8d86c65ec68c116f434957a02438149255`

`OpenGVLab/InternVL2-2B` · ModelScope `84186377b073a61444b2dd9caa98f70965cbe4d4` · `cat.png` SHA-256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.5.1+cu124 · `275890.0` | cscg-qh04 · 1 × RTX 4090 | 14.074 | `5ec415397a08d79d32a285c3d4399fbbb16874b7eaeca47c903e2a6bf1be3281` |
| [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/b386c9923534a2504f23f39eb1b4d6530dc5c08b) · `276052.0` | cscg-qh04 · 1 × RTX 4090 | 275.301 | `5c3d86f05f9db5b362c2a135c9cc4e634fdaf64331adeef97e65ee692ca93ab5` |

Each run passed one test with zero errors, failures or skips. The unchanged test ran Swift before the LMDeploy pipeline with the original image, prompt, 64-token limit and exact reply equality assertion. Pytest setup supplied the three Swift names imported at script entry. Git objects or LFS digests covered 18 model files.

LMDeploy 0.7.1 used TurboMind for text generation. Native `275848.0` failed vocabulary loading. The profile uses SentencePiece 0.1.99. Native replies diverged in `275866.0`. Trace `275874.0` identified two missing newlines. Both environments added a newline after eosys and eoh in the private InternVL2InternLM2 template to match the model template. Both native paths used the image span [42,1322) with matching text tokens outside it.

Candidate `275933.0` failed during initialization of parameters without storage. The candidate loader constructed the model in FP16 under no_init_weights and checked names, shapes, dtype and CUDA placement of 346 vision parameters in each load. Observer `275983.0` incorrectly read is_cuda on a native Var. Both final extract_feature calls recorded Jittor FP16 inputs [5,3,448,448] and outputs [5,256,2048] with device storage, device index 0 and DLPack (2,0). All 532 source digests stayed unchanged. Fallback counters were zero before, during both observations and after execution. Sampled memory maxima were 5578 MiB native and 21502 MiB candidate. Short peaks may be missed.

Only within-environment reply equality was verified. Cross-framework numerical parity, quality, default installation and Jittor-only text generation remain unverified. Execution receipt SHA-256 `3167e9fe73c4d6345254f33ee24894a2276373235499ceea41ad78a81fd670b9`, vision trace SHA-256 `699398f865f5dbce82195e64200e13aaed8942c634641def40b69e80dc1e3b3e`.
