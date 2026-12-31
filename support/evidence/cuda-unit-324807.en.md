# CUDA L1 · 324807.0

[tests/deploy/test_dataset.py::test_vllm_origin](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_dataset.py#L48)

The official test launched the vLLM server directly. Slurm step 324807.0 exited 0:0 on one RTX 4090 on cscg-qh04. JUnit recorded one pass in 2640.422 seconds with no failures or skips. All 1,000 generation requests returned HTTP 200 with nonempty choices and nonempty first-choice text. The finish reason was stop for 612 replies and length for 388.

This covers only Jittor 2.0.2 and vLLM 0.29.0 in the [private eager configuration](https://github.com/JittorEcosystem/jittor-ms-swift/commit/0123e02584de6a71ee4810568775a65210d09428). InferRequest accepted the dataset routing field and omitted it on the wire. VLLM_USE_FLASHINFER_SAMPLER=0. Step 306698.0 completed only 121 requests within 810 seconds. This run extended the outer pytest timeout to 2,700 seconds with the official source, inputs and request settings unchanged. Parent fallback counts were zero before and after pytest. The first worker observation found all 7,615,616,512 parameters on cuda:0 as Jittor tensors and zero fallbacks.

The optional DeepGEMM import lacked libtorch.so. After application shutdown the resource tracker reported one semaphore to clean up. Native step 306504.0 completed 1,000 requests without retaining per-response text for comparison. CUDA L1 only. Worker fallback count at exit, response quality, numerical alignment, default compilation and performance remain unverified.

Qwen/Qwen2-7B-Instruct · 39693e977abe9d530648468641ad032a02ba93f7

SHA-256

- test_dataset.py f163a546b336949f9147c82961a6289124ea1a8e357339eb9f3028ed9d2a82bc
- official.xml a763ead1e45bcbd35e146c98ca89641d5c47f3a1a99677239dbc1e07100eaac6
- receipt.json c443b230c81ebcf5de3583d8ed68c168087a159190582ca3bfcda78fd570cf1d
- response-summary.json d64685e1085e0cb8475ec0b7c698e50a8b3f187c37cb87e5861e9cf8e9b7c62d
- worker-1219138.json e5664ab96f355938c3dfece2bad0680589bcc3862ef294aee3fae2f30c9287c6
- candidate.log b51d51dcdf915c0d6e22dd5393b950ffbf1e578846801f556eefede5251190aa
- step 3a30f1da64e36b25942fa5fbd94a794c20f826c409efe151b2681951d2392faf
- devices.csv 973b7e3fc5dd3db570b771577fe8a90819da788c5c82753d8018474c5efdf230
- archive-status.txt 0a5248d6594eff4b2c9f8c945686f6aa290f34eaa828c7bb9b0ab11f83b5a993

## Original batch deployment scope

The [paired records](dataset-vllm-pairs-324807.json) cover the official client, which prints the response count. Each backend returned 1,000 HTTP 200 responses with nonempty choices. Both candidate runs required fail-on-fallback mode and checked the fallback counter before every GPU worker model execution. No final worker counter was collected. The original workflow is accepted for the recorded eager configuration. It specifies no text accuracy, training or speed threshold. No numerical L2 credit.

Native step 306504.0 logged EngineDeadError after the final response and the server shutdown request. The application completed shutdown.
