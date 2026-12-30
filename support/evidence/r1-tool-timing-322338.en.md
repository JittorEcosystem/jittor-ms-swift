# DeepSeek-R1-Distill-Qwen-7B tool response timing

Step 322338.0 took 80 seconds on one RTX 4090 and exited with 0:0. Two independent processes ran the pinned `_test_tool(engine, system='')` helper sequentially on the same GPU using the [tool template repair](a-r1-tool-profile-313336.en.md) and [numerical comparison](r1-tool-l2-317722.en.md) configurations. The input included a supplied Beijing weather result. Temperature was zero and the output limit was 512 tokens.

Each process warmed up twice and timed five calls with CUDA synchronization before and after each call. Timing covered request construction through the returned reply and excluded model loading. Median latency was 739.039 ms for native and 1141.583 ms for the candidate, a ratio of 1.545. GPU memory sampled every 100 ms including loading peaked at 15056 and 15178 MiB respectively, a ratio of 1.008. Both observations were within the limits of 3× latency and 2× peak memory.

All 14 replies matched the archived text exactly. Only the candidate enabled Swift debug logging, and its timing includes that overhead. Each candidate call matched the 105 input and 38 generated tokens and recorded 1064 FlashAttention hits with zero fallback. This measurement covers the adapted configuration only. No pytest rerun or additional unmodified acceptance credit.

`tests/test_align/test_template/test_tool.py::test_deepseek_r1_distill` · [JSON](r1-tool-timing-322338.json)
