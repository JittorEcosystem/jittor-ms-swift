# Qwen2-0.5B: three original CUDA L2 stages

Pinned MS-Swift 4.5.2 upstream: `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`. This page grants only independent CUDA L2 for three original nodes in `tests/infer/test_transformers_engine.py`. The exact model is the official source's `Qwen/Qwen2-0.5B`. Original messages, batch4/1/1, temperature0, max_tokens32/32/16 and stream configuration are retained, without a substitute model or shortened generation. The official file SHA256 is `1dacd27eb825f55fd213df70e4e2dc8072c72e9ec6bda1983f955557f6ebf536`.

Original pytest assertions in `261093.4` pass all three nodes with zero failures, errors or skips. `261093.5` captures and independently recomputes the complete original-request generation trajectory against independent Native PyTorch `248461.0`, reusing that reference without rerunning Native. Each step actually uses one RTX 4090; Slurm GPU token `2` is a GPU identifier, not a two-GPU count.

| Original official node (file prefix above) | Forwards | Compared arrays | Last-position full-vocabulary logit rows | Maximum absolute error | New level |
|---|---:|---:|---:|---:|---|
| `test_batch_infer` | 32 | 128 | 128 | 0 | L2 passed |
| `test_stream_infer` | 19 | 76 | 19 | 0 | L2 passed |
| `test_single_infer_with_system` | 16 | 64 | 16 | 0 | L2 passed |

All 67 forwards and 268 arrays meet original `atol=.01, rtol=.01`. Every comparison covers the last position's complete 151936-token vocabulary, rather than only argmax or sampled entries. All logits are finite and bytewise identical, including signed zero; argmax, input tokens, attention masks, position IDs and final responses match. The full FP32-value state SHA256 of all 290 actual CUDA BF16 parameters is `5e45ee33093d7121857ae197bc6ebecc2db2edd13480705e2cd686fb49e71238` on both sides. Independent raw-byte verification also confirms equality of all 268 arrays; Native and candidate canonical aggregates share SHA256 `3d098d04709b24a798c8c5f7e5568154a2846561f95b9bcc5971c008c8bc01e3`. Capture is unhooked. The producer's diagnostic label is retained; independent full-artifact verification grants the selected L2 result.

Candidate Transformers is 4.46.3. The private 22-file integration tree is `e7d799ef03eeca4f1383a98731e9ab9723ad8f77`, based on `bb35b7f56d9d3bbc18c0c55988281c4b8f7b1721`. The actual core SHA256 is `746f2f652326253c162ed010d5f4ca70d84a54a403cc80c95eeb6ad74c7fbdd5`, with a genuine current build stamp checked during device admission. There are 1608 actual FA2 hits, no misses and zero candidate fallbacks. Shared BF16 default biased-Linear Native preference/first-candidate selection and error-cache repair are recorded source conditions; component repair alone does not grant official acceptance.

Lower-level regressions remain separate: native two-case `261054.3` and Torch 26-case precision/gradient/HVP `261054.4` evidence from the 29a6 ancestor is retained within its scope. Current e7 source `261093.3` reruns only the modified offset-alignment case. These are component results, with no additional official credit or certification of all 22 files or the entire core.

The complete archive inventory contains 32 entries / 305,070,480 bytes, including duplicate counts for reused reference links. Every entry was independently SHA256-checked on a second read. Raw NPZ arrays remain outside this repository; small receipts, JUnit, comparisons and verification conclusions are archived separately. Runtime APIs report peak allocated/reserved values of 1,532,647,936 / 1,582,301,184 bytes, retained only for capacity and scheduling, not L4 acceptance. See [structured evidence](b-qwen-original-l2-20261213.json).

Only L2 increases by three. Existing L1 is retained; no new L1, L3, L4 or complete-node acceptance is added. Training L3 is inapplicable to these inference nodes, and the originals contain no explicit performance threshold, so this batch grants no L4. The integrated core has no installable release commit and default dependency pins are not certified. Earlier failed artifacts remain preserved; other models, requests, sizes, runtimes and default installation are outside this result.

## Full acceptance review on 2026-12-17

The increment above describes the December 13 L2 batch. The original JUnit report, independent numerical verdict and bytewise verification file match all three SHA256 digests in the structured evidence. All three cases passed L1 and L2. The batch and streaming statistics assertions require positive sample and generated token counts. The system prompt case checks response structure and content availability. None involves training or sets a performance threshold, so L3 and L4 do not apply. The [group B CUDA inventory](../accepted-unit-nodes.json) now counts all three as fully accepted for the tested configuration. Per-level totals remain unchanged.
