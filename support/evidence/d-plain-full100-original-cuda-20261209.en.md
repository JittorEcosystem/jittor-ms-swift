# Group D Qwen2: original full100-request CUDA inference

[中文](d-plain-full100-original-cuda-20261209.md) · [English](d-plain-full100-original-cuda-20261209.en.md)

The unchanged [ff512877 original](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer.py), `tests/infer/test_infer.py::test_infer`, passes at candidate Step `251668.3` (JUnit1passed, no failures/skips), reusing native full100-request Step `247363.0`. All100 requests, max_batch_size16, BF16 and unset max_tokens are preserved.

qh04/s1 allocated one RTX4090 and8CPU/96GiB, physicalGPU1/logicalcuda:0. All339 BF16 parameters and actual logits are CUDA;329 forwards and zero fallbacks. All100 materialized replies are nonempty, with2400 prompt and4700 generated tokens. Their single unique text is a coherent English identity answer to the original question. Native output prints only the first two replies; no all100 cross-framework text equality is claimed. Independent numerical L2 is unmeasured and receives no credit: the original has no numerical reference/assertion. L3 is inapplicable without training/recovery; L4 is inapplicable without a requested benchmark or performance claim. No additional sample matrix is imposed.

Qwen2-7B-Instruct revision `39693e977abe9d530648468641ad032a02ba93f7` has four fully verified shards totaling15,231,271,872bytes, staged in exclusive job-local storage. The tested private environment uses core `38696f73a830918593b75053b4a59aa160a46508` plus the recorded InternLM2 selector patch (diff SHA-256 `6fdf2238fe0fa862e9fd7d61fbab21f5f36d724873b76e9dbfcc8baa3bf9c69e`), Transformers4.48.3 and the original standalone backend fixture; default dependency pins remain unverified. Original source SHA-256: `c807eb79b698df8fdffc4f600205d4d0fc00c946729b48fd4d33e981e5f1970d`.

The Job took31m38s and compute Step16m11s including cold compilation. The500ms sampled process-tree peak15,264MiB may miss transients and is only a scheduling lower bound. Job and compute Step completed0:0. [Machine-readable acceptance](d-plain-full100-original-cuda-20261209.json) records raw artifact hashes; private receipt SHA-256 `b6e57a0943dea469dc56549449a3625e32107d206f686843e863ad129cd3dbd1`. Raw logs, device observations and100 returned texts remain outside the repository.

This adds one CUDA L1 node and one deduplicated full original-workload record after the [two logprobs nodes](d-logprobs-original-cuda-20261209.en.md). Current balanced D scope has8/18 GPU configurations covered and10 remaining, plus5CPU-only nodes not scheduled for GPU credit. Reward8192-block quality does not cover its original32768-block default. The group remains incomplete; official skips0.

D SGLang original stream: native241827.0 / candidate251750.0; CUDA L1 +1, current D9/18GPU scopes covered,9remaining; no nonempty-content/numerical-parity claim. [Evidence](d-sglang-stream-original-cuda-20261209.en.md).
