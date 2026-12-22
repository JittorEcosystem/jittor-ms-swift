# InternVL2-2B image question answering · configured CUDA L1 / L2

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

## Isolated vision comparison

Native `282672.0` and candidate `287248.0` each used one RTX 4090. The isolated candidate used cuDNN 9.1 and explicitly selected the native eager attention path. An earlier hook on Jittor Var missed the model call. A diagnostic probe applied a CUDA row reduction at the tensor softmax call with FP16 input and output and FP32 accumulation. It ran in all 24 layers with zero fallbacks. The default runtime remains unchanged.

All 346 parameter and buffer records matched. Of 13 checkpoints, the first 11 matched exactly from the pixels through the first vision block. The projection and flattened features describe the same values. Of 2,621,440 final values, 58,748 differed with maximum absolute error 0.00390625. None exceeded `0.01 + 0.01 × |native value|`. This check alone establishes neither generation quality nor performance.

FP32 SHA-256 · 282672.0 `ae4fb0f12a3c0d1e2a42e8d11e57fac46310e91ae3338130b2cd81980c6e1ae7` · 287248.0 `7142d762f97a1f38d5041b9c29d5e4434f026c13daf805604f01600077434f1e`

## Generation scores for one image request

Native `287278.0` and candidate `287280.0` each used one RTX 4090. The original Swift `_infer_image` helper ran with additional TurboMind weight hashing and score capture. Input IDs and image ranges matched. Each path reproduced its vision hash above. Both used greedy decoding with top-k 1 and different automatically assigned random seeds.

All 171 weight shapes, types and value hashes matched. At step 24 the native path chose 24619 and the candidate chose 18392. The replies differed. Across the 24 × 92,553 scores up to and including the first divergence, 707,312 exceeded tolerance. The maximum absolute difference was 0.22623. The cross-runtime comparison failed L2 under the same tolerance as above.

FP32 SHA-256 · 287278.0 `4e2a669af4d14593f0cb96b24481cc53d0a895ce06212fa6017104fc0b9c0800` · 287280.0 `07af515a05c4f54d1709d94a7c4a6796b4536a6e7e8f69874a3c5379b7fc86b9`

## Configured CUDA L2 passed

Layer comparison `287296.0` and `287297.0` localized the first difference to `mlp1.0`, the LayerNorm before projection. Two checks covered the outputs of all 24 vision blocks. The projection inputs matched as well. On top of the isolated configuration above, candidate `287339.0` used the existing CUDA Welford implementation on the 4096-wide FP16 projection input with the original weights, bias and epsilon. Automatic selection for FP16 previously covered only width 1024.

The comparison reused native `287278.0`. Each step used one RTX 4090. All 171 TurboMind weight value hashes matched. The four projection sublayers and all 2,621,440 visual feature values matched exactly. Both paths used greedy top-k 1 with different automatically assigned seeds. The input IDs, image ranges, 65 full vocabulary rows of 92,553 scores (6,015,945 total), row argmax positions, generated IDs and replies matched exactly. The candidate recorded zero fallbacks.

L2 covers the single official Swift `_infer_image` request under this isolated configuration. The comparison did not evaluate pipeline scores, default installations or performance.

SHA-256 · FP32 `4e2a669af4d14593f0cb96b24481cc53d0a895ce06212fa6017104fc0b9c0800` · probe `11d3253e27789142221d4c7fb3830b66d8a64e9dfb0a3375eed54eaf6cf022b4`

[CUDA L4 measurements](g-astra2-internvl2-l4-20261222.en.md) · `290137.0`
