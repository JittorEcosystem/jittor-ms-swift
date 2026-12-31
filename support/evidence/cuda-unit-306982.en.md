# CUDA L1 · 306982.0

[tests/deploy/test_dataset.py::test_vllm](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_dataset.py#L36)

The original test passed on one RTX 4090 on cscg-qh04. Slurm exited 0:0. JUnit reported one pass in 1177.660 seconds with no failures or skips. All 1,000 generation requests returned HTTP 200 with nonempty choices verified by the client.

This result covers only the private Jittor 2.0.2 and vLLM 0.29.0 eager configuration. The [profile notes](https://github.com/JittorEcosystem/jittor-ms-swift/commit/0123e02584de6a71ee4810568775a65210d09428) document child-process resolution. VLLM_USE_FLASHINFER_SAMPLER=0 selected the built-in sampler. The external watchdog was 1200 seconds. Inputs, request parameters and test source were unchanged. All 7,615,616,512 worker parameters were Jittor tensors on cuda:0. The worker reported zero fallbacks at first execution and the parent recorded zero before and after the test.

API functionality only. InferRequest accepted dataset routing metadata without forwarding the field to the server. The earlier external timeout at 306713.0 is retained. Optional DeepGEMM import reported a missing libtorch.so. The server child exited with -15 during cleanup. Default compilation, numerical alignment, performance and text quality remain unverified.

Qwen/Qwen2-7B-Instruct · 39693e977abe9d530648468641ad032a02ba93f7

SHA-256

- test_dataset.py f163a546b336949f9147c82961a6289124ea1a8e357339eb9f3028ed9d2a82bc
- official.xml f0ff5be8dd6f71b37da724a7524805e1b7562729632bc7f5757e236917008b8b
- receipt.json e7ca102743bfc9ce4a76c57fbd905cadb60637d17ea08fcf7d1e76620377adf5
- worker-2701567.json 64542a14323ce755b01286097c2bf42b6bfd016419f0eeb919b2490eaab5469b
- candidate.log a2dcadca638985291946cf60e623025e14aff324c2306b2628cccb6474371386
- step a6a55d524b259b92332bce1f1f6545d035607ffd0794a5fc75df1210179a8e42
- devices.csv 973b7e3fc5dd3db570b771577fe8a90819da788c5c82753d8018474c5efdf230
- archive-status.txt f60bb3f342a44a713f8e39e7d5b88a76fd1ef0efbdbe95f207f337ed52f2d992

### Comparison with native step 306505.0

[Swift InferStats totals](dataset-usage-306982.json) cover 1,000 completed requests per run across two native reporting windows and 30 Jittor windows. Each run reported 154,531 prompt tokens. Native generated 29,937 tokens and Jittor generated 29,098, a difference of 839. Equal prompt totals do not establish per-request input identity.

Both runs used seed 42, temperature 0.8 and max_tokens 256. Native used FLASH_ATTN and FlashInfer sampling. Jittor used TRITON_ATTN with FlashInfer sampling disabled. Both set result_path=None and retained no individual replies. These records cannot establish the cause of the difference or assess answer quality.

## Original batch deployment scope

The [paired records](dataset-vllm-pairs-324807.json) cover the official client, which prints the response count. Each backend returned 1,000 HTTP 200 responses with nonempty choices. Both candidate runs required fail-on-fallback mode and checked the fallback counter before every GPU worker model execution. No final worker counter was collected. The original workflow is accepted for the recorded eager configuration. It specifies no text accuracy, training or speed threshold. No numerical L2 credit.
