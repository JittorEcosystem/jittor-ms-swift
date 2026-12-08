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
