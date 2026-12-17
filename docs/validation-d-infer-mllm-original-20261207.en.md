# Group D official Qwen2-VL inference validation boundary

Pinned source: [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2), [`tests/infer/test_mllm.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_mllm.py). The [support evidence](../support/evidence/d-infer-mllm-original-20261207.en.md) has the same scope.

| Original node | Observed CUDA result | Scope |
|---|---|---|
| `test_infer` | Step `243418.0`, cscg-qh06/s2, one RTX 4090, `cpu8,mem64G,gpu1`; `1 passed, 1 warning in 20.12s`, Slurm `COMPLETED 0:0`; one nonempty text and one nonempty image response, 775 prompt and 287 generated tokens | Private fixtures match the source direct entry; exact frozen PNG bytes served for the original URL at the transport boundary; network image fetch not verified |
| `test_stream` | Step `243429.0`, cscg-qh06/s2, one RTX 4090, `cpu8,mem64G,gpu1`; `1 passed, 3 warnings in 26.39s`, Slurm `COMPLETED 0:0`; two consumed text streams, 217 tokens each | The original function iterates only the first, text generator. The image generator is unconsumed and unawaited coroutine warnings remain |

The first `test_infer` step `243408.0` generated its text response but failed on the image request because the compute-node proxy at `127.0.0.1:18790` refused connections. The later private transport adaptation returns only the previously fetched 813,102-byte PNG for the original URL, with SHA256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`. Original functions, request URLs, and assertions are unchanged. Passing steps used physical GPU UUIDs `GPU-3250e799-714f-2b11-3dab-5200f92d28f9` and `GPU-6fd1a026-ac64-eea5-bf24-8f267ef29efa`. Their 500 ms process-tree sampled peaks were 16,878 and 16,452 MiB, lower bounds that can miss short peaks.

All five model shards at fixed revision `ddf2be4f398218a8bd809b0d73c4bbe193c48f9e` were verified. Functional CUDA L1 is credited only to the work each node actually executed. The original tests contain no independent quality reference. A Jittor comparison, quality L2, and performance L4 remain open; training and resume L3 do not apply. The off-repository acceptance record has SHA256 `3b3673870e4291f4833ab83361e3cff2c6d9adb07db7bfeca0a9e9fe7d319b0b`.
