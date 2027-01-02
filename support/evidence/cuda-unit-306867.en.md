# CUDA L1 · 306867.0

[tests/deploy/test_logprobs.py::test_vllm](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_logprobs.py#L87)

The original test passed on one RTX 4090 on cscg-qh10. Slurm exited 0:0. JUnit reported one pass in 564.792 seconds with no failures or skips. Model discovery, non-streaming generation and streaming generation each returned HTTP 200.

This result covers only the private Jittor 2.0.2 and vLLM 0.29.0 eager configuration. The [profile notes](https://github.com/JittorEcosystem/jittor-ms-swift/commit/0123e02584de6a71ee4810568775a65210d09428) document child-process resolution. VLLM_USE_FLASHINFER_SAMPLER=0 selected the built-in sampler. The external watchdog was 810 seconds. Inputs, request parameters and test source were unchanged. All 7,615,616,512 worker parameters were Jittor tensors on cuda:0. The worker reported zero fallbacks at first execution and the parent recorded zero before and after the test.

This is an API functionality result only. Both requests returned 28622 for 123 × 234. The correct answer is 28782. The test checks neither the answer nor logprob values. Optional DeepGEMM import warned about missing libtorch.so. The server logged shutdown completion and the parent recorded child exit code -15. Default compilation, numerical alignment, performance and full acceptance remain unverified.

The launch log records a successful overlay checksum check. In the archived worker, every call to `execute_model` checks that `backend_fallback` is `error` and the counter is zero before running the model. A failed check raises an exception. The worker writes its parameter report once. No counter was captured at worker exit.

The [paired logs](deploy-logprobs-274132.json) cover 274132.0 and 306867.0. Each backend printed 21 positions per mode, including the end token. At all 84 positions the five distinct candidates had finite, nonpositive log probabilities in nonincreasing order. The selected token, UTF-8 bytes and log probability matched the first entry. This checks the response format and internal consistency. The scores differ between backends.

Qwen/Qwen2-7B-Instruct · 39693e977abe9d530648468641ad032a02ba93f7

SHA-256

- test_logprobs.py 83bdb395a9dfe64b6cd4c54beb1c12bb5896f3d4a9541d235e25f22a5acf4c93
- official.xml dec5e994e418d894de3b8ecbe5e498c8731567473b7c04c533534206bb2d2270
- receipt.json d01598390734bc597012621ff285e628c3150934bc6ba98a29a44cf4b808111a
- worker-1158121.json dc0967d9ad03083c579695fdf48fcaa6d2ecb7695ba5c91488343aa8e4ebf38c
- candidate.log 0887a00688c11cae62e6b2ec72fafa457c95525495ec0cbc59f7831d8d281b68
- step 2fcbbff217acfa52f8feae986dfa7f242104978f433dcac0acea3e3e96acd851
- devices.csv ee7d870e7e6d7279f869b670a74d2bbcd9f9290b7ca12526a17cc64757382cff
- archive-status.txt 4926cb603e86783b3b1457ee2ddf52f54594142ed0e391940355a6ae86934970
- overlay-89.tar.zst `8fc209d83e97ceb737a507f22554a22297527248a43f0c30bc017149ed495eef`
- overlay/vllm/v1/worker/gpu_worker.py `f8ce441d277fd527fe6f5bb93677c8b14e9f74b1ca684b276e576f7516700545`

[Native control 326428.0](deploy-probabilities-326423.json) used one RTX 4090 on qh06 with eager execution, Triton attention and built-in sampling. Against 306867.0 all 42 selected tokens matched. Identical top-five rankings increased from 38 to 39 and the largest absolute selected log probability difference fell from 0.057778 to 0.056635. The joint change cannot isolate any one operator. After the client finished, the harness terminated the server as in the original test. The server exit code was −15.

Official steps 274132.0 and 306867.0 passed CUDA L1 for model discovery and both request modes. All 42 selected tokens matched. Log probabilities and top-five order differed. L2 remains unverified. Both returned 28622 instead of 28782. The test asserts neither arithmetic accuracy nor cross-backend probability equality.
