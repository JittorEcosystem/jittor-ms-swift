# Qwen2.5-VL-3B-Instruct · CUDA L1 · 312953.0

[tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl_video](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py#L130)

On 2026-12-28, Slurm reported exit 0:0 on cscg-qh08 with one RTX 4090. JUnit recorded one pass in 711.037 seconds with no errors, failures or skips. The original full-text video assertion passed. The 26 prompt tokens, all 64 output tokens and the full text matched native step 307014.0. All 3,754,622,976 worker parameters were Jittor Vars on cuda:0. Parent and worker fallback counts were zero.

The [isolated video profile](https://github.com/JittorEcosystem/jittor-ms-swift/commit/53e3563efb7e3ca5e51c14f951eb2fb0f026916b) used vLLM 0.29.0 with one sequence, multimodal profiling disabled and a 3072-token batch budget. It retained the model, 18 input frames, 8192 context length, 0.6 memory fraction and original assertion. The profile corrects the frame-rate metadata and visual operation order. Step 312450.0 matched 110 prefill digests. Step 312554.0 previously diverged at output token four. The updated worker disables automatic graph replay, reads the existing cache via the actual block table and uses single-token projection and 22-way split attention. Step 312840.0 matched all 45 first-layer digests across the first three decode calls.

This CUDA L1 functional result applies only to this profile. Performance and broader cross-environment numerical validation remain open.

Qwen/Qwen2.5-VL-3B-Instruct

SHA-256

- test_vllm_vlm.py d4ec570b932924562b780308b126e366fad5340c9887d9cdfb49f0b85f72913f
- baby.mp4 fc6562a172eb9cb3c760a3c9992349c1faa2c793c112b7b9e50bd5cb17c2164d
- model-00001-of-00002.safetensors 41a8895c164b4d32bae6b302f4603fcbc1797f32dafa45c7e9bcda23c6755df8
- model-00002-of-00002.safetensors 365531ff8752420e89dee707b79d021fb2d6e25abafe486f080555a4fe6972e4
- raw.log e4b83038ba212ac8bcc1c9944edccc1929f5dc73daa6062b1404e1ac44148a32
- runner.log 922579d454f484c4ed3adf2a4cb3a057ab7027ecad58e6cd36bed2c1f2d50e31
- junit.xml a656ad845f327471456173caf1bc2ea08b339c2cf2af0267296ce59a91fbf6c6
- generation-trace.jsonl e4739eb4c9040bff40b3981c345a4e1a5f29321bc7bd5af92c31fef35ef6c7f9
- worker-evidence.json f1222f9aa61966a972293a7f87f9aaa17badaf46032900b7008a6544440877a6
- receipt.json b840a9ef3a19892d89b78322555978c67bb6d58d4781b4e46d946e78a1455e6a
- step 0dafc10061e998ed14993c255f8a356fcf8a263ab4d7630140ed8f2c212c5527
- device 9f1d0f5327417c9a6b9348746fcc311361c9a0c8940bf626e02fd6688a1c57d6

## CUDA v2 video test

The pinned test checks the entire caption. Native 307014.0 on qh04 used vLLM 0.7.3. Candidate 312953.0 on qh08 used the 0.29.0 profile above. Each used one RTX 4090 and passed the original assertion. Count the scoped test once with the existing L1 record. Earlier failures remain above.

[Load and comparison records](qwen25-video-324056.json) include load-only steps 324037.0 and 324056.0, each on one RTX 4090 on qh06. All 824 source tensors matched across 644 and 580 BF16 runtime parameters with tied embeddings. Fusing weights and biases in 32 vision MLPs accounts for the 64-entry difference. Scheduler limits were 256 versus one sequence and 8192 versus 3072 batched tokens. Both ran one request.

Native vision stores frequencies. The candidate holds a rotation cache and input normalization buffers. Of 1,048,576 language rotation cache entries in the first 8192 rows, 103 differed, starting at zero-based row 459 with a maximum absolute difference of 0.00390625 across the sample. Prefill and decode compute rotations directly from positions in the [scoped kernel](https://github.com/JittorEcosystem/jittor-ms-swift/blob/53e3563efb7e3ca5e51c14f951eb2fb0f026916b/tools/astra3_q25/video_decoder/rotate.cu). Independent prefill captures matched all 151,936 finite first-step scores. Full scores for the remaining 63 steps were unavailable. No L2 credit. Training, recovery and performance are outside the test, so L3 and L4 do not apply.
