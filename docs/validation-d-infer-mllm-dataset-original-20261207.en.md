# Group D official 1000-image inference validation boundary

Pinned source: [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2), [`tests/infer/test_main.py::test_mllm_dataset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_main.py). The [support evidence](../support/evidence/d-infer-mllm-dataset-original-20261207.en.md) has the same scope.

| Original node | Observed CUDA result | Scope |
|---|---|---|
| `test_mllm_dataset` | Step `243499.0`, cscg-qh06/s2, one RTX 4090, `cpu8,mem64G,gpu1`; `1 passed, 1 warning in 3764.83s`; root job and numeric step `COMPLETED 0:0`; all 1000 JSONL rows matched frozen requests | Original 7B body, dataset syntax, and streaming setting with frozen Arrow and same-URL JPEG offline transport adaptation |

All five Qwen2-VL-7B-Instruct shards are pinned to revision `ddf2be4f398218a8bd809b0d73c4bbe193c48f9e`. The pinned Swift loader selected 1000 requests in source order from the frozen 8000-row raw Arrow. The image bridge returned previously verified JPEG bytes for the same URLs and recorded `requests=1000 unique=1000`. The original test function and assertions were unchanged. The complete verifier found zero errors across 1000 rows, and the original log contains 1000 responses. The physical device UUID was `GPU-3250e799-714f-2b11-3dab-5200f92d28f9`. The 500 ms process-tree sampled GPU memory peak was 17,842 MiB, a lower bound on transient peak.

CUDA functional L1 is credited only within this offline transport scope. Live remote dataset and image fetching on the compute node, an independent Jittor comparison, quality L2, and performance L4 remain open. Training and resume L3 do not apply. The complete off-repository acceptance record has SHA256 `2759cab3899aa1d957ab4aad1ad97b2e75980f83002c12ae49487cb77e22138d`.
