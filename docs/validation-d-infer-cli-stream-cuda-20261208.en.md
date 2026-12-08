# Group D CLI and text-stream Jittor CUDA validation

The [support evidence](../support/evidence/d-infer-cli-stream-cuda-20261208.en.md) has the same scope. Upstream is fixed to [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

| Original node | Native side | Jittor execution and actual device | Accepted conclusion |
|---|---|---|---|
| [`test_main.py::test_cli`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_main.py) | Reuse `243442.0`, 1 passed | `247048.0`, qh04/s1, one RTX 4090 (physical 3), eight CPUs, 96 GiB; Job/Step `COMPLETED 0:0`, official JUnit 1 passed | Frozen `Hello`, `exit`; nonempty reply followed by exit. All 730 parameters on CUDA, ten logits forwards on `cuda:0`, fallback zero |
| [`test_mllm.py::test_stream`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_mllm.py) | Reuse `243429.0`, 1 passed | `247032.0`, qh04/s1, one RTX 4090 (physical 1), eight CPUs, 96 GiB; Job/Step `COMPLETED 0:0`, official JUnit 1 passed, two warnings | Original `temperature=0, stream=True, logprobs=True`. Two consumed text streams, 387 CUDA logits forwards, fallback zero. Image stream not consumed |

Both candidates loaded the five weight shards of model revision `ddf2be4f398218a8bd809b0d73c4bbe193c48f9e`. Of 730 parameters, 729 were bfloat16 and one float32; all were actually on CUDA. Frozen CLI stdin SHA256 is `57f97677b26e9f0cffd4654296f0da92284dfc17cf2d07cde6d1a925ce644781`; the actual reply was “Hello! How can I help you today?”. CLI test source SHA256 is `cf2fcc9ab7ffc3a0ee4fb08f8f3f84bc440731869ca07c8b8435f7a6f8933202`; stream test source SHA256 is `92b3bf38c51ab5b58a0a631f957259d540dc3eb5123e64b078bbfe3f6ecab7c5`.

Candidate core was `38696f73a830918593b75053b4a59aa160a46508`, with Transformers 4.48.3. Reused native runs used Torch 2.6.0 and Transformers 4.51.1. Candidates used private fixtures and a Qwen2-VL generation-position boundary bridge whose SHA256 is `16bd74f14393345b71d7004e7584d32cd1f28744f1cf54a0e96d260ac62b7c3d`. No runtime bridge was added to the default package in this publication, and current default pins are not certified. Original functions, requests and assertions are unchanged. Functional success under these runtime versions does not establish cross-backend numerical agreement.

The stream original iterates its first, text generator twice. Two unawaited-image-coroutine warnings remain unchanged; there is no image-stream credit. CLI does not establish `test_cli_jinja`, and this batch does not cover candidate failures of non-streaming image inference. The 500 ms sampled peaks were 16,552 and 16,772 MiB; these are not full transient maxima and grant no L4 performance credit. L2 remains open. The originals contain no training/resume assertions, so L3 is not applicable. The full unit-test row remains open.

Raw logs, models, run directories and complete acceptance material remain outside the repository. Verified artifact SHA256 values:

| Artifact | CLI | Text stream |
|---|---|---|
| Official JUnit | `60d7954b2ff0ecb79bee022dc06132b7f3a3e2ee22c3f0ab854ea239466440e3` | `ac3ed39355a15ca9f002c4b10807cc063640e62d2ce7e8a6285ad028027a4645` |
| Raw console file | `13487573455364ee3cabd7f452f3811c83c46116a805aadf9837c259c5d5f20b` | `8a4765e384f12eedaabdd20f5a12469baeb9f6d284316bffe603beb7979f3f1f` |

Private batch acceptance record SHA256: `b03254bd05311a0c151b2f8e14f4be8d084ace44542c632d047b1fcd9b08b58c`. It binds artifacts, reused native Steps, actual CUDA parameters/forwards, zero fallback and Slurm terminal states, and accepts only these two bounded L1 results.
