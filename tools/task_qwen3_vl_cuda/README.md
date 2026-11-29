# Qwen3-VL 4090 training reproduction

[简体中文](README.zh.md)

Use Linux, CUDA 13.0, Python 3.11, DeepSpeed 0.18.9, and two RTX 4090 GPUs for `mixed` or four for `zero3`. Prepare separate native and candidate environments. Use Transformers 4.57.6 for `mixed` and 5.2.0 for `zero3`, with the pinned MS-Swift checkout, PEFT, Accelerate and the example's data dependencies. ZeRO-3 also requires Liger. The Liger adapter checks its pinned implementation hash at startup.

Set the following as absolute paths before launching.

| Variable | Value |
|---|---|
| `SWIFT_SOURCE` | Clean checkout at `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` |
| `MODEL_DIR` | Original public Qwen3-VL-4B-Instruct or Qwen3-VL-30B-A3B-Instruct snapshot |
| `TRAIN_CACHE` | Prepared ModelScope and Hugging Face cache with the original datasets and VideoChatGPT media for mixed |
| `CUDA_HOME` | CUDA 13.0 toolkit |
| `RESULT_DIR` | Unique new directory outside this repository per execution |
| `PYTHON` | Python executable for the selected environment |

For native, use PyTorch 2.11.0+cu130 and FlashAttention 2.8.3. The native runner keeps the worker settings of the historical PyTorch receipts. For candidate, install Jittor and jittor-compat at the commits in `stage_runtime.py`, point `NCCL_ROOT` at the NCCL headers and libraries, and set `JITTOR_FLASH_ATTN_JITTOR_SRC` to the official CUDA source with CUTLASS. Select exactly the requested cards with `CUDA_VISIBLE_DEVICES`. Candidate training uses zero DataLoader workers. The preprocessing pool runs with GPU visibility cleared.

```bash
tools/task_qwen3_vl_cuda/run.sh mixed native
tools/task_qwen3_vl_cuda/run.sh mixed candidate
tools/task_qwen3_vl_cuda/run.sh zero3 native
tools/task_qwen3_vl_cuda/run.sh zero3 candidate
```

Allocate a separate `RESULT_DIR` for each invocation. The launcher uses the existing allocation and never submits a Slurm job. Patches apply to temporary copies under `TMPDIR`. The upstream Swift checkout and model snapshots are read-only inputs. Review `training.log`, the candidate rank logs under the temporary Jittor cache and the final checkpoint under `RESULT_DIR/output`. The mixed candidate logs gradient norms from step 10 onward and captures the inputs to an update if its norm exceeds 8 or becomes nonfinite.

The source requirements and recorded GPU scope are described in the [validation record](../../docs/validation.en.md#examples-models-qwen3-vl).
