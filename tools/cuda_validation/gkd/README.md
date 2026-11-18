# GKD CUDA validation source

This directory preserves the exact test and helper bytes used by Slurm step `188171.121` (COMPLETED 0:0, 1 passed, 0 failed/skipped, backend fallback 0). The test is an adapted strict node for the public Swift GKD route; it is not the complete upstream suite.

## Files and original SHA-256

- `tools/test_public_swift_gkd_cuda.py`: `57cf4f83cf9b80c258df42681a51b60f4ba5f8834aecd77835a747ce2214199b`
- `tools/gkd_audit_callback.py`: `844e1436b84331676bad46626bfe6b659a11922df8c2d3b37b9de743031fb57d`
- `tools/reload_gkd_cuda.py`: `41fa8cba70f1faa0952258924d68c2601433edf68792db9e4c450989d2931f94` (full hash in the original receipt)
- `data/math-four-row.jsonl`: `2d0899530546d02f9af8bed5ad82b0f3d89aab9f6edf399ff1823be7fa9354db`

The three Python files are byte-identical to `tasks/T04-GKD-public-20261109-v2/tools/`; the public four-row fixture is from `tasks/T04-GRPO-Transformers-20261109/contract/grpo-math-fixed-v10-format-prompt.jsonl`. The host-specific Slurm shell runner was deliberately excluded.

## Dependencies and invocation

Run inside an exclusively leased CUDA GPU step with Jittor 2.0.2, ms-swift 4.5.2, TRL 0.26.2, PyTorch compatibility, NumPy and pytest; keep the compatible core and model assets pinned. The original pass used Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`, core commit `fa124604ffbca11ec2236b647d0725621d5b1298`, compat commit `f82913e38fbf0487e64a898449a75e1021e520c4`, and core file SHA-256 `daad6b156acb2bc7215b7db16952689981dbae0b058635fa1bac4d7a801e22a7`. Original student/teacher `model.safetensors` SHA-256 values: `9cd8fc8c85a197b8c551d6b931b5709fe2611889d6b44945876472fecdf77cad` and `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`.

Set `T04_GKD_STUDENT`, `T04_GKD_TEACHER`, `T04_GKD_DATASET` (the included fixture), `T04_GKD_OUTPUT` and `T04_GKD_TRACE` to local asset/output paths. Output and trace must not exist yet. Set `T04_GKD_RELOAD_SCRIPT` to this directory's reload helper; `T04_GKD_EXPECTED_CORE` to the installed core file; `T04_GKD_EXPECTED_CORE_SHA256`, `T04_GKD_STUDENT_WEIGHTS_SHA256`, `T04_GKD_TEACHER_WEIGHTS_SHA256`, `T04_GKD_DATASET_SHA256` to the pinned SHA-256 values above. Set `HF_HUB_OFFLINE=1`, `MODELSCOPE_OFFLINE=1`, and the isolated Jittor cache/environment. No model download is part of this test.

From this directory in the leased step:

```sh
PYTHONPATH="tools:${PYTHONPATH:-}" python -m pytest -q tools/test_public_swift_gkd_cuda.py::test_public_swift_gkd_full_vocab_and_topk_cuda
```

The original `pool.py run` selected that node under the task directory. Relocating these exact source bytes into this repository has not itself been rerun on CUDA; the accepted result is the original step and its [evidence](../../../docs/cuda-evidence/public-swift-gkd-188171-121.md). This covers one full-vocab step and one top-k16 step, each with strict gradient/update/fallback and independent CUDA checkpoint reload checks. Larger models, multiple GPUs, and the complete upstream test suite remain untested.
