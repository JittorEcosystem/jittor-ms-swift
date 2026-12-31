# Qwen2.5-VL-3B-Instruct · CUDA L1 · 313798.0

[tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py#L80)

On 2026-12-28, Slurm reported exit 0:0 on cscg-qh04 with one RTX 4090. JUnit recorded one pass in 694.152 seconds with no errors, failures or skips. The original full-text image assertion passed. The 26 prompt tokens, 64 output tokens and all 318 characters matched native step 306934.0. All 3,754,622,976 worker parameters were Jittor Vars on cuda:0. Parent and worker fallback counts were zero.

The [isolated image profile](https://github.com/JittorEcosystem/jittor-ms-swift/commit/38aac103463dd9b327603dbcf2a8cb8e4fd434a8) used vLLM 0.29.0 with one sequence and multimodal profiling disabled. It retained the original model, image, 8192 context length, 0.6 memory fraction and assertion. Step 313078.0 located the first difference in the first visual block's QKV projection. Step 313139.0 compared bias fusion and rounding order. Step 313267.0 diverged at token 46. Step 313520.0 used the same fused QKV projection across all 32 visual blocks and matched all 37 visual digests. With automatic graph replay disabled, step 313646.0 scored all 46 forward calls and recorded a tie at token 46.

This CUDA L1 functional result applies only to this profile. Step 313646.0 matched the visual projection but still differed at language layer zero. Layerwise numerical agreement and performance remain unverified.

Qwen/Qwen2.5-VL-3B-Instruct

SHA-256

- test_vllm_vlm.py d4ec570b932924562b780308b126e366fad5340c9887d9cdfb49f0b85f72913f
- cat.png c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da
- model-00001-of-00002.safetensors 41a8895c164b4d32bae6b302f4603fcbc1797f32dafa45c7e9bcda23c6755df8
- model-00002-of-00002.safetensors 365531ff8752420e89dee707b79d021fb2d6e25abafe486f080555a4fe6972e4
- raw.log 9b6e6a23359d9f6950c7e50dd971bd6799b154dedc31fa1eaa02b94e720cc5c6
- runner.log 169dadd421106bc7c2ea11e4ad89af0e3ecba79d008f27ec4bde3f8e4c349400
- junit.xml 0ba67c62bab39a816e10cf5d4af10516340a9381b8fe81bf7a5824812805f911
- generation-trace.jsonl 679dc384e175c5f137703092d5f19a984573f354e95ef65dff8c2a1fc63fb4c3
- worker-evidence.json 83d0b5c7a54c1eb72e1bf691456b8084ad2eff031a6cc96076f445b183d258c4
- receipt.json df5f36afd865f97760caaf0587dd7582ffa4a062abf1e0f6360bffb542fbf3c0
- step 7ebb21992c1bace6867ab8105750758d70e82af4314af0ce11a033e0634baced
- device 300c14a2a7c2170c63948b722fb14f1473b52618a61d3bd9c47f9d64120d0d0a

## Isolated prefill profile

Native step 307233.0 and Jittor step 316639.0 each used one RTX 4090 on qh08 with identical prompt IDs. The isolated prefill profile used verified normalization, fused QKV bias, rotary embedding and causal attention paths. From layer 5 onward it also used the verified reduction order for post-attention normalization.

[All 72 digests across both returns of 36 layers](qwen25-image-prefill-316639.json) matched. Each tensor contained 754 × 2048 BF16 values hashed as contiguous FP32. Both first tokens were 785. The comparison excludes final normalization, full scores and subsequent decoding. The official acceptance level is unchanged.

## First decode comparison

[Step 316714.0](qwen25-image-decode-316714.json) ran on one RTX 4090 on qh15 and reused native step 307233.0. All 26 unexpanded prompt IDs and the first 15 naturally generated tokens matched. All 74 prefill digests matched, including the final normalized output and all 151,936 scores.

The probe restored the original candidate decoding path after prefill. At the first decode step, the two outputs of layer 0 differed at 1,731 and 1,373 of 2,048 elements respectively. The step had 140,980 differing scores with maximum absolute error 0.25. All 1,036 digests across the 14 decode steps differed. This observation carries no numerical acceptance credit.

## Image layer 0 at the first decode step

The [operator comparison](qwen25-image-split-317529.json) reused native step 317133.0. Capture 317136.0 failed to reproduce the historical output and was excluded. Step 317429.0 read 755 positions across 48 blocks using the live block table. Both K and V matched the native digests, while 195 of 2,048 attention context elements differed. Step 317492.0 tested one through six splits on saved inputs. Only six matched exactly.

Step 317529.0 kept cache writes and scheduling intact and used the six-split output only for layer 0 at the first decode step. All 15 measurements matched bitwise with zero Jittor fallbacks. The remaining 35 layers and scores are unverified for this profile. Acceptance is unchanged.

## CUDA v2 image test

[Native 306934.0 and candidate 313798.0](qwen25-image-313798.json) each used one RTX 4090 on qh04 with vLLM 0.7.3 and 0.29.0 respectively. The native launcher verified the image. Both sides matched all 12 model files, prompt and generated IDs and the entire 318-character caption. Both JUnit reports passed the pinned assertion. Count this configuration once with existing L1 credit. The 306511.0 native failure and later probe differences remain recorded. The video load checks are separate. No model L2, training or performance credit.
