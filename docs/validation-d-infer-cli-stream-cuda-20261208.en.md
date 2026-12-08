# Group D CLI and multimodal-inference Jittor CUDA validation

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

## Two additional bounded L1 results on the same day

| Original node | Native reuse | Formal candidate execution | Actual scope |
|---|---|---|---|
| `tests/infer/test_mllm.py::test_infer` | `243418.0` | `247187.0`, qh04/s1, one RTX 4090 (physical 1), eight CPUs/96 GiB; Job/Step COMPLETED 0:0, JUnit 1 passed | Nonempty replies to the same text and byte-frozen original image; 775 prompt tokens, 268 generated tokens, two samples; 268 CUDA logits forwards, fallback zero |
| `tests/infer/test_main.py::test_cli_jinja` | `243440.0` | `247207.1`, qh04/s1, one RTX 4090 (physical 3), eight CPUs/96 GiB; Job/Step COMPLETED 0:0, JUnit 1 passed | Explicit original Jinja template, frozen Hello/exit, actual reply “Hello! How can I help you today?”; ten CUDA logits forwards, fallback zero |

The same fixed model, core, Transformers 4.48.3, 730 CUDA parameters and dtype distribution apply. Non-streaming binds the R6 private bridge SHA256 `4cea57aa418ca9d7534e75d92f231d181cf3fa8c7571754b6c108124ed9b9d9a`; Jinja uses bridge SHA256 `16bd74f14393345b71d7004e7584d32cd1f28744f1cf54a0e96d260ac62b7c3d` above. The 813,102-byte image has SHA256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`. Only the byte-identical transport bridge is verified, not live network retrieval. The 500 ms sampled peaks were 17,574 and 16,552 MiB; no L4 credit.

Earlier non-streaming failures 246818.1, 246862.0, 246948.0, 247026.2 and 247105.0 remain retained. R6 supports only its executed functional scope and has not been released as a general factory/concat core fix. Native and candidate natural-language text and generated-token counts are not identical; no independent L2 is granted. Repository scope and explicitly required numerical gates are assessed separately, without adding a verbatim-text equality requirement.

| Artifact SHA256 | Non-streaming MLLM | Jinja CLI |
|---|---|---|
| Official JUnit | `d3a3f5cf79c6b9222d8c95208866bab4c672effa115bb0369a60f86bbc70a715` | `751b9d6352bc2c7ceedf9008310a5c229c982b3ee6fe6dcecb35188de4b75533` |
| Raw console | `cc554572937e4f18f6b3b5bce983ab5aa308fe02ab2e0a227e2a02474aa947ff` | `8e7aa534d0bcabd957d62cf5972650f877b57c59a92a6a8e720b89644dd846b9` |

Private additional acceptance record SHA256: `03608ce8944d7dbc0f707df0556141d031d19f6fb66c2b8ec101c2f5009da831`. The two batches establish four conditional L1 results. Independent L2, current default pins and full-group acceptance remain open; the stream image generator is still unconsumed.

## Remaining scope for the two original MLLM nodes

Offline original-body/output review finds no extra GPU experiment required in the recorded conditional environment. Independent elementwise L2 remains unmeasured with no numerical pass credit; L3/L4 are inapplicable. The unconsumed image-stream and unverified-default-pin boundaries remain. See the [original-scope review](../support/evidence/d-infer-cli-stream-cuda-20261208.en.md#original-scope-review-the-two-mllm-nodes).
