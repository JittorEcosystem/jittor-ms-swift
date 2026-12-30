# Group D CLI and multimodal-inference CUDA functional L1

The fixed upstream is [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2). This batch completes the Jittor CUDA functional side of two original nodes and reuses their accepted native results. The [validation detail](../../docs/validation-d-infer-cli-stream-cuda-20261208.en.md) records configuration and artifact digests.

| Original node ID | Reused native side | Formal Jittor Step | Functional scope |
|---|---|---|---|
| `tests/infer/test_main.py::test_cli` | `243442.0` | `247048.0`, 1 passed | Default Swift template, frozen one-turn `Hello`, `exit` interaction; actual reply: “Hello! How can I help you today?” |
| `tests/infer/test_mllm.py::test_stream` | `243429.0` | `247032.0`, 1 passed, 2 warnings | The original consumes its first, text stream twice. The image generator is unconsumed; no image-stream credit |

Both Jittor Jobs and formal Steps reached Slurm `COMPLETED 0:0`. Each used one RTX 4090, eight CPUs and 96 GiB at cscg-qh04/s1. All 730 model parameters and observed logits were on `cuda:0`. CLI recorded ten forwards and text streaming recorded 387; fallback was zero in both. The 500 ms scorer-tree sampled peaks were 16,552 and 16,772 MiB respectively. These are lower bounds on transient peaks, with no performance-pass claim.

Acceptance is conditional on Qwen2-VL-7B-Instruct revision `ddf2be4f398218a8bd809b0d73c4bbe193c48f9e`, Jittor core `38696f73a830918593b75053b4a59aa160a46508`, candidate Transformers 4.48.3, and private fixture and generation-position boundary bridges retained outside this repository. The bridges align generation-entry behavior with the accepted native environment; original tests, requests, weights and assertions remain unchanged. These bridges have not been released as default-package behavior. This is conditional original-test L1 evidence and does not certify current default dependency pins out of the box.

The first batch grants no independent numerical L2, training/resume L3, or performance L4 credit. Historical candidate failures of non-streaming `test_mllm.py::test_infer` remain separate; its later success is recorded below, without extrapolating from text streaming. The full official unit-test row remains partially verified.

## Same-day addition: non-streaming and Jinja originals

| Original node ID | Reused native side | Formal Jittor Step | Additional functional scope |
|---|---|---|---|
| `tests/infer/test_mllm.py::test_infer` | `243418.0` | `247187.0`, 1 passed | Nonempty replies to the original text request and the byte-frozen original image |
| `tests/infer/test_main.py::test_cli_jinja` | `243440.0` | `247207.1`, 1 passed | Explicit original Jinja template; frozen Hello/exit produces a nonempty reply and exits |

Both Jobs and Steps reached `COMPLETED 0:0`. Each used one RTX 4090, eight CPUs and 96 GiB at qh04/s1. All 730 parameters were on CUDA, observed logits on `cuda:0`, and fallback zero. Non-streaming recorded 268 forwards and Jinja ten. Non-streaming uses a separately versioned R6 private generation-position bridge. These conditions remain part of acceptance; default-package factories or concat APIs are not certified as repaired. Earlier failures are not relabeled.

This page now covers conditional CUDA L1 for four original nodes. Image functional credit comes only from non-streaming `247187.0`; the stream's unconsumed-image boundary remains unchanged. Independent numerical L2 and completion of the group remain open. The [validation detail](../../docs/validation-d-infer-cli-stream-cuda-20261208.en.md) retains artifact digests for both batches.

## Original-scope review: the two MLLM nodes

The fixed test body (SHA-256 `92b3bf38c51ab5b58a0a631f957259d540dc3eb5123e64b078bbfe3f6ecab7c5`) contains no numerical reference or alignment assertion in either function: it runs inference and prints replies and usage. Under the [original-scope acceptance rule](../../docs/testing.en.md#cuda-acceptance-v2), no new token/logit equality, PPL, or extended-sample matrix is scheduled for these two nodes. Their original-body requirements are covered in the stated conditional environment; this grants neither independent numerical L2 nor default-pin certification.

Review of retained original outputs shows that native `243418.0` and Jittor `247187.0` answer the original text prompt and describe the frozen image as a blue-eyed fluffy kitten with mixed black, white and gray fur. Wording and generated lengths differ and remain recorded; verbatim equality is not required. Streaming `243429.0` / `247032.0` first printed replies address the original prompt, each run cumulatively consumes two text samples, and image generators remain unconsumed. The candidate combined console contains an interleaved Transformers cache warning; this is not evidence that the model generated the warning. Full streaming token or logprobs equality is not claimed.

This is an offline scope/output review, with no new GPU execution, L1 node count or numerical pass credit. L3 is inapplicable because neither node trains or restores state; L4 is inapplicable because no original/requested performance benchmark or acceleration claim applies. Private fixture/position bridges, original warnings, historical failures, and unverified default pins remain explicit. The [machine-readable scope receipt](d-mllm-original-scope-20261208.json) has SHA-256 `d24e8ecf18149f331dafaaf0932ca9f5e1f949ead01f168da4e358f20dc42d22`. This conclusion covers only these two MLLM nodes, not the remaining group scope.

## Full review of the default and Jinja CLI cases

The 2026-12-17 review covers `test_cli` and `test_cli_jinja`, transferred to group G. Both pinned functions invoke inference. The second explicitly selects Jinja. PyTorch and Jittor steps were `243442.0` and `247048.0` for the default template, and `243440.0` and `247207.1` for Jinja. All four passed on one RTX 4090 per step and exited 0:0. They answered `Hello` with “Hello! How can I help you today?” and exited on `exit`. Each Jittor run recorded ten CUDA forwards and zero fallbacks.

The frozen input, native consoles and observer files matched their recorded hashes. Both candidate console hashes matched after the original validators’ text-mode newline normalization. The [inventory](../accepted-unit-nodes.json) counts both cases as complete under the documented private fixture and runtime conditions. Under the [original-scope rules](../../docs/testing.en.md#cuda-acceptance-v2), neither case requires an independent numerical metric, training or resume, or a performance benchmark. Level totals are unchanged. Default installation and speedups remain unverified.
