# Qwen3Guard first forward pass

[中文](a-qwen3guard-splitkv-20261219.md) · [Verification data](a-qwen3guard-splitkv-20261219.json)

The repaired configuration passed the last-token L2 check for the original [test_qwen3_guard](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py) prompt. Candidate step 278107.0 ran for 98 seconds on one RTX 4090 on cscg-qh04 and reused native step 241899.0. All 303 input tokens and the mask matched. All 310 loaded BF16 parameters matched the checkpoint. All 151,936 logits matched bit for bit, with both tolerances unchanged at 0.01. The previous comparison had 103,516 outliers. FlashAttention handled 28 calls with zero fallbacks.

Native CUDA profiling in 277963.0 showed split-KV and combine kernels during prefill. Jittor [873ab3b92](https://github.com/King-Wood-Shen/jittor/commit/873ab3b9233c7f7f5d8477455c156e916116dd43) applies the official FlashAttention split heuristic to square causal prefill. Step 278084.0 reproduced native first-layer outputs exactly on native inputs. Historical candidate inputs still gave 85 differences. The full-model capture was independent. The comparator copies a source field from its historical contract. The two verified source hashes identify the current implementation.

[Earlier L1 and limited L4 records](a-guard-reviewed-20261217.en.md) stand separately. Neither was rerun. No performance inference is made for the new build. Pinned full-acceptance counts remain unchanged.
