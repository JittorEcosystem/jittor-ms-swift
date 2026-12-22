# InternVL2_5-4B image question answering · configured CUDA L1 / L2

`tests/test_align/test_lmdeploy_vlm.py::test_internvl2_5` · MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `7e8d2c1a71517655fa20ac8642a62a8d86c65ec68c116f434957a02438149255`

`OpenGVLab/InternVL2_5-4B` · ModelScope `36c3b89d3cc5fb8d1187ff316e79c17cd56d3376` · `cat.png` SHA-256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.5.1+cu124 · `278789.0` | cscg-qh04 · 1 × RTX 4090 | 17.849 | `29e20a75a987dcbc04d2aac433459ff8192c6e51f95b49eeaa220231e3abcaf1` |
| [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/b386c9923534a2504f23f39eb1b4d6530dc5c08b) · `278808.0` | cscg-qh04 · 1 × RTX 4090 | 310.481 | `ecde851e597b595019a56be53b07274c0928f9436b95128050f8bbb317898840` |

Each run passed one test with zero errors, failures or skips. The unchanged test ran Swift before the LMDeploy pipeline with the original image, prompt, 64-token limit and exact reply equality assertion. Pytest setup supplied the three Swift names imported at script entry. Both runs verified the same 17 model files.

The candidate used LMDeploy 0.7.1 with a private vision loader. It checked the shard index and verified shapes, dtype and CUDA placement of 346 vision parameters on each load. The queue propagated asynchronous exceptions to the caller. TurboMind generated text. Both final extract_feature calls recorded Jittor FP16 inputs [5,3,448,448] and outputs [5,256,2048] with device storage, device index 0 and DLPack (2,0). All 532 source digests stayed unchanged. Fallback counters were zero before, during both observations and after execution. Sampled memory maxima were 21480 MiB native and 22298 MiB candidate. Short peaks may be missed.

The official test verified reply equality within each environment. A separate comparison reused native step `278789.0` and captured only the Swift `_infer_image` path in candidate step `282575.0`. Each ran on one RTX 4090 on cscg-qh04. All 1,332 input IDs, the image range `[41, 1321)` and all 63 token IDs returned by TurboMind matched. The candidate vision path recorded zero fallbacks. Both vision embeddings had shape `[1280, 2048]` after FP32 conversion, with different SHA-256 digests. See the [comparison record](g-astra2-internvl25-4b-20261219.json).

Cross-framework numerical parity, quality, default installation and Jittor-only text generation remain unverified. Execution receipt SHA-256 `7b794d50d1535a717b150eacb0f85ada2ab6abbaac98f3c55d7be73eb994b624`, vision trace SHA-256 `c3df38c8253c6920b7d65d1b137ec07abbf9b8cbbce0e4e74aea7817e709508b`.

## Isolated vision comparison

Native `282673.0` and candidate `287249.0` each used one RTX 4090. The isolated candidate used cuDNN 9.1 and explicitly selected the native eager attention path. An earlier hook on Jittor Var missed the model call. A diagnostic probe applied a CUDA row reduction at the tensor softmax call with FP16 input and output and FP32 accumulation. It ran in all 24 layers with zero fallbacks. The default runtime remains unchanged.

All 346 parameter and buffer records matched. Of 13 checkpoints, the first 11 matched exactly from the pixels through the first vision block. The projection and flattened features describe the same values. Of 2,621,440 final values, 88,929 differed with maximum absolute error 0.0078125. None exceeded `0.01 + 0.01 × |native value|`. This check alone establishes neither generation quality nor performance.

FP32 SHA-256 · 282673.0 `0babb2373b816ab7e0eb8ff7c680fa416dde7b7c89f636f1479d2911624d50fd` · 287249.0 `7245232e1402bf0256c38fc4a6d76002a9a979aaee12758adffed79602ed916f`

## Generation scores for one image request

Native `287279.0` and candidate `287281.0` each used one RTX 4090. The original Swift `_infer_image` helper ran with additional TurboMind weight hashing and score capture. Input IDs and image ranges matched. Each path reproduced its vision hash above. Both used greedy decoding with top-k 1 and different automatically assigned random seeds.

All 327 weight types and value hashes matched. The 36 QKV biases had shape [2560] on the native path and [1, 2560] on the candidate. The replies and all 63 generated IDs matched. Of 63 × 151,674 scores, 2,844,157 exceeded tolerance. The maximum absolute difference was 0.27880. The cross-runtime comparison failed L2 under the same tolerance as above.

FP32 SHA-256 · 287279.0 `72cf7e79d0792e833ded11cbd13a6500b79d1752462217e3085680e370df4fcf` · 287281.0 `22ae9c11e228556e5bcf2998f893bd5ad8b2f5bbd9969e22140e58a74e84eae9`

## Configured CUDA L2 passed

Layer comparison `287302.0` and `287303.0` localized the first difference to `mlp1.0`, the LayerNorm before projection. Two checks covered the outputs of all 24 vision blocks. The projection inputs matched as well. On top of the isolated configuration above, candidate `287340.0` used the existing CUDA Welford implementation on the 4096-wide FP16 projection input with the original weights, bias and epsilon. Automatic selection for FP16 previously covered only width 1024.

The comparison reused native `287279.0`. Each step used one RTX 4090. All 327 TurboMind weight value hashes matched. The four projection sublayers and all 2,621,440 visual feature values matched exactly. Both paths used greedy top-k 1 with different automatically assigned seeds. The input IDs, image ranges, 63 full vocabulary rows of 151,674 scores (9,555,462 total), row argmax positions, generated IDs and replies matched exactly. The candidate recorded zero fallbacks.

L2 covers the single official Swift `_infer_image` request under this isolated configuration. The comparison did not evaluate pipeline scores, default installations or performance.

SHA-256 · FP32 `72cf7e79d0792e833ded11cbd13a6500b79d1752462217e3085680e370df4fcf` · probe `e0473bf837b56c6ca15914656abb8d6a65dd9d7138cc23f73fd10402991c083a`

[CUDA L4 measurements](g-astra2-internvl25-l4-20261222.en.md) · `290138.0`
