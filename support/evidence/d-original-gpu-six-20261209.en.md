# Group D GPU originals: six bounded results

> Later update(2026-12-10): this page retains its historical/bounded8192 results. Original32768 export now passes, but its new-artifact frozen500 quality fails; see[the current scope](d-reward-original32768-functional-quality-20261210.en.md). No complete-node credit is added.

[中文](d-original-gpu-six-20261209.md) · [English](d-original-gpu-six-20261209.en.md)

At fixed [MS-Swift ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2), this batch adds the paired Qwen2 streaming original and reviews five retained nodes; only five unchanged-workload original scopes enter the deduplicated accepted inventory. Each result remains conditional on its recorded model, private repairs/fixtures and dependencies; default pins are not certified. Current balanced D scope has 23 tracked IDs:18 GPU and 5 CPU-only. Six bounded stage results are retained; five original-workload scopes are covered and 13 GPU IDs remain incomplete, and no official skip is claimed. Historical four-worker collected counts retain their original scope and are not current scheduling denominators.

| Original node ID | Native Step | Candidate / quality Steps | Bounded acceptance |
|---|---|---|---|
| `tests/export/test_quant.py::test_bert` | `236600.0` | original `239500.0`; quality `239573.0/.1/.2` | Original L1 and frozen 500 holdout budget pass; elementwise differences retained. [Evidence](../../docs/validation-d-export-bert-gptq-original-20261205.md) |
| `tests/export/test_quant.py::test_fp8` | `239507.0` | original `239604.0`; quality `244836.0`, `244838.0`, `244849.0` | Original L1 and frozen 512-row/63,484-output-token PPL budget pass. [Evidence](../../docs/validation-d-export-fp8-native-20261205.md) |
| `tests/export/test_quant.py::test_reward_model` | 8192-block original `239522.0`; scoring `241066.0`, `241892.0` | fixed export `247523.0`; quality `248469.0` | Only bounded 8192-block L1/frozen500 quality pass; default 32768 remains OOM/incomplete, no full inventory credit. [Evidence](d-reward-gptq-fixed-500-20261208.en.md) |
| `tests/infer/test_mllm.py::test_infer` | `243418.0` | `247187.0` | Original text/image execution and output review covered; no new numerical-parity credit. [Evidence](d-infer-cli-stream-cuda-20261208.en.md) |
| `tests/infer/test_mllm.py::test_stream` | `243429.0` | `247032.0` | First text stream consumed twice; image generators unconsumed; original scope reviewed. [Evidence](d-infer-cli-stream-cuda-20261208.en.md) |
| `tests/infer/test_infer.py::test_stream` | `247373.0` | `251620.12` | New original GPU execution and printed-output review, detailed below. |

Each compute Step above used one RTX 4090. Quantization acceptance follows the previously frozen task-quality budgets, without claiming identical tensors. The three generative originals contain no cross-framework numerical reference/assertion; no added token/logit, PPL or extended-sample matrix is required from their source/purpose. Independent elementwise parity remains unmeasured and receives no credit. L3 is inapplicable to these export/inference originals with no training/recovery; L4 is inapplicable without an original/requested performance benchmark or performance claim.

## New Qwen2 streaming original

Unchanged test SHA-256: `c807eb79b698df8fdffc4f600205d4d0fc00c946729b48fd4d33e981e5f1970d`. Its fixture only supplies the original standalone transformers branch. Qwen2-7B-Instruct revision `39693e977abe9d530648468641ad032a02ba93f7` has four shards totaling 15,231,271,872 bytes, fully verified in Job-private scratch. BF16, max_batch_size 16, temperature 0, stream=True, logprobs=True and unset max_tokens retain the original configuration. Both calls create 100 requests, but the original consumes gen_list[0] only each time: not 100/200 completed responses.

Candidate `251620.12` ran on qh04 with one RTX 4090, physical index 3/logical CUDA 0. Job/compute Step both COMPLETED 0:0; JUnit 1 passed and 2 original unawaited-coroutine warnings. All 339 BF16 parameters and observed logits were cuda:0; 90 forwards, fallback 0. Native generated 86 tokens cumulatively, candidate 90. The first printed reply is identical, nonempty and answers the original identity prompt. The second stream is consumed without printing text; no second-text or all-token/logprobs equality is claimed. Unconsumed 99 streams and original warnings do not confer asynchronous-API coverage.

The fixed private core is `38696f73a830918593b75053b4a59aa160a46508` plus the recorded `6fdf2238` InternLM2 selector patch, with Transformers 4.48.3. No Qwen2-VL position bridge was loaded here. The original test body is unchanged; observer hooks record device, forward and request/output boundaries. Total Job time 22m42s and compute-Step time 8m18s include cold compilation. The 500 ms process-tree sampled peak 15,202 MiB can miss transients and is scheduling evidence only, not a performance comparison.

The [machine-readable summary](d-original-gpu-six-20261209.json) records per-node evidence/hashes. New stream receipt SHA-256: `c45ad5b21480d508e2e4729a109fc2ff84bc3748cedce1298a45dd9e06554326`; JUnit SHA-256: `298ecce2c8d8fd969cd35c7365b64af0be7eb24f128a8cfb6c68deae0856f980`. Raw logs, device observations and asset receipts remain private. This adds only one CUDA L1 node, reuses the other five, grants no CPU-only GPU credit, and does not complete group D.

## Reward default-workload boundary

Private commit `4ee48ea6` explicitly applies `block_size = min(block_size, 8192)`. The original default 32768-block native run `239516.0` requested a 32 GiB attention allocation and failed with OOM. The passing `239522.0`, fixed export `247523.0`, and frozen500 quality `248469.0` must retain their 8192-block condition. Consequently only BERT, FP8, the two MLLM originals and Qwen2 streaming enter the complete inventory; Reward is excluded. An unchanged test body does not imply unchanged internal workload, and 8192-block quality does not establish 32768-block acceptance. Restoration requires the original block length with a memory-equivalent implementation repair or a suitably larger single GPU. The known OOM is not rerun here; ready missing cases remain first.

Later same-day update: both logprobs originals are complete; [later acceptance](d-logprobs-original-cuda-20261209.en.md) records seven current D GPU scopes. The five-covered/thirteen-incomplete counts here are the earlier batch snapshot; the Reward default32768 boundary remains.
