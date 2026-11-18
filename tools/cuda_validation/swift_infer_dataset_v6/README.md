# Public Swift dataset infer CUDA validation package

This package reproduces the bounded adapted public `swift infer` dataset path.
The upstream source is `tests/infer/test_main.py::test_dataset(infer_backend='transformers')`;
that function needs an explicit backend argument and its remote Qwen2-7B and Alpaca
assets are outside this validation. The collectable adapted node is
`tests/test_public_swift_infer_local_dataset_cuda.py::test_public_swift_infer_stream_two_local_dataset_rows_cuda`.

The fixture has two distinct local user prompts. The test requires two ordered,
nonempty streamed results; exact four-key normalized user messages (`role`,
`content`, `loss: null`, `loss_scale: null`); exact assistant messages; streamed
query and response console text; the official `swift infer` child and
`swift.pipelines.infer_main`; `TransformersEngine`, Qwen2ForCausalLM, all 338
parameters on `cuda:0`, FP32, CUDA use, RTX 4090, fallback delta zero, the
frozen core SHA, and JUnit exactly 1 pass/0 fail/0 skip. The runner verifies
the complete hot JIT file inventory before and after, with one pinned mutable
`jittor.lock`. Any other cache addition, deletion, or byte change fails closed.

## Required external inputs

Provide these environment variables from the execution host. None is bundled:

| Variable | Meaning |
| --- | --- |
| `SWIFT_DATASET_STATE_ROOT` | Root containing the pinned source and installed environment paths in `source-manifest.json` |
| `SWIFT_DATASET_SWIFT_SOURCE` | Swift source tree under that root |
| `SWIFT_DATASET_PYTHON`, `SWIFT_DATASET_SWIFT_BIN` | Executables from the validated Python environment |
| `SWIFT_DATASET_MODEL` | Existing local Qwen2.5-1.5B-Instruct model directory; files are checked against the nine-entry SHA manifest |
| `SWIFT_DATASET_CACHE_ROOT`, `SWIFT_DATASET_CACHE_NAME` | Existing full warm Jittor root and its effective cache name |
| `SWIFT_DATASET_ROOT_WRITER_LOCK` | Dedicated mutex shared by all writers to that full cache root |
| `SWIFT_DATASET_LOCK_INODE`, `SWIFT_DATASET_LOCK_UID`, `SWIFT_DATASET_LOCK_GID`, `SWIFT_DATASET_LOCK_MODE` | Trusted execution-host identity of its one `jittor.lock`; mode is octal |
| `SWIFT_DATASET_EXPECTED_CORE_SHA256` | `4ab2e00a741a97e87db273ebac87370da1fb3ba45deee37b8946dd6a02a2ffbf` |
| `SWIFT_DATASET_NVCC` | CUDA compiler executable from the validated CUDA 12.2 toolchain |
| `SWIFT_DATASET_OUTPUT_ROOT` | New empty run-output directory, separate from the cache |

The source manifest pins 1,233 external source/environment files and nine
model files by relative path and SHA. It includes installed `datasets 3.6.0`
`METADATA` and the actual Swift runtime files. The cache manifest pins 1,428
nonlock files by relative path and SHA, including the loaded core. No model
weights or private datasets are copied into this package.

Run `identity.py before` with the validated environment before GPU submission.
The only supported execution is one approved pool child step, with the variables
above exported to the child:

```bash
python3 "$SWIFT_DATASET_POOL_PY" run \
  --owner "$SWIFT_DATASET_OWNER" --job-id "$SWIFT_DATASET_PARENT_JOB" \
  --gpus 1 --cpus 8 --memory-gb 32 --time 00:30:00 \
  -- bash "$PACKAGE/run.sh"
```

The runner reserves its last five minutes for evidence by capping pytest at
20 minutes. It writes `pytest.log`, JUnit, CLI stdout, the normalized JSONL,
runtime/core/fallback receipt, before/after identity, and `SHA256SUMS` under
the selected output root. Original execution `188171.146` failed on a
two-key expected user message; corrected execution `188171.148` was a bounded
adapted pass. Their raw logs and exact pool command remain in the owner
evidence receipts; they are intentionally outside this portable package.

Validated versions: Python 3.11, Swift 4.5.2 at `ff512877`, `datasets 3.6.0`,
Transformers 4.56.2, PEFT 0.17.1, Jittor 2.0.2, CUDA 12.2. The package does
not cover the original remote model/dataset, vLLM, SGLang, distributed
inference, model-answer quality, or throughput. New-repository status and main
publication belong to cuda-control.
