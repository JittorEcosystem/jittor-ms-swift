# FP16 pretraining CUDA validation source

These are the exact strict adapted test and helper bytes used by `188171.134` (COMPLETED 0:0, 1 passed, 0 failed/skipped, fallback 0). The public Swift `swift pt` / `pretrain_main` route was tested with Qwen2-0.5B, FP32 model weights, FP16 autocast, LoRA, and the four-row public fixture. The original upstream `tests/train/test_pt.py::test_pretrain_minimal` was not directly run.

## Original source and dependencies

- `tools/test_public_swift_pretrain_cuda.py`: SHA-256 `128e06f4daa96d1e1e7cf32e40c5f969cd67fb9940463ac22a0da825ffef478b`
- `tools/pretrain_audit_callback.py`: SHA-256 `744d35537215b991526cba2fb68a1cf9728ea8f2b570f0ab55213ccb0d728c19`
- `tools/reload_pretrain_cuda.py`: SHA-256 `7542b863884644a476b7600cecfa76d80f15ef1de3041ec5ab7773d1e79b779a`
- `data/pretrain-four-row.jsonl`: SHA-256 `7a59fc17c2e5518e2842a7fc8679f03c68e8e97479fc43e70ae1a597b40e7e0c`

The Python sources are byte-identical to `tasks/T04-PRETRAIN-FP16-SCALER-20261118/v6/tools/`; the fixture is from `tasks/T04-public-swift-pretrain-qwen2-20261109/data/`. The host-specific runner is excluded. The original environment used Jittor 2.0.2, ms-swift 4.5.2, Swift commit `3a2aced985c95e396a314ce6b226da49a61ccc82`, and installed core file SHA-256 `c26c91f309fc710f8b0967ad9915ebf21892f924e1c19914aed9493d2cf1b03b`. Pin the corresponding core/compat identity and local Qwen2-0.5B assets; do not download assets implicitly.

Set `T04_PRETRAIN_TASK` to this directory; `T04_PRETRAIN_MODEL` to local Qwen2-0.5B weights; `T04_PRETRAIN_DATA` to the included fixture; `T04_PRETRAIN_OUTPUT` and `T04_PRETRAIN_TRACE` to distinct writable paths; `T04_PRETRAIN_EXPECTED_CORE` to the actual installed core file and `T04_PRETRAIN_CORE_SHA256` to its pinned hash. Run in an exclusively leased CUDA GPU step with isolated Jittor cache:

```sh
python -m pytest -q tools/test_public_swift_pretrain_cuda.py::test_public_swift_pretrain_fp16_default_scaler_cuda_checkpoint_reload
```

The original `pool.py run` used the same node under its task directory. This relocated copy has not itself been rerun on CUDA. The original strict result observed eight optimizer attempts, three real overflow skips, five LoRA updates, and an independent fresh-process CUDA checkpoint reload without fallback. Earlier failed steps remain retained; this does not promote other precision, model, multi-GPU, or whole-directory configurations. See [bounded evidence](../../../docs/cuda-evidence/public-swift-pretrain-188171-134.md).
