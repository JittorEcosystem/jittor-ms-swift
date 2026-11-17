# Public Swift GKD CUDA · 188171.83

**Validation passed / 验证通过** for this bounded adapted configuration. Formal count remains **41/151**; bounded supplemental result 41.

| Evidence | Verified result |
| --- | --- |
| Slurm | `188171.83`, cscg-qh13, actual 1 GPU, `COMPLETED 0:0` |
| Strict pytest | `tools/test_public_swift_gkd_cuda.py::test_public_swift_gkd_full_vocab_and_topk_cuda`; JUnit 1 passed, 0 failed, 0 errors, 0 skipped; pytest exit 0 |
| Configuration | Local Qwen2-0.5B adapted public Swift GKD, one CUDA optimizer step in each of `full_vocab` and `topk16` |
| Loss input | Full-vocabulary mode presented full logits; top-k mode presented `[1,33,16]` at `gkd_loss_input`. A separate downstream JSD observation is not treated as this input assertion. |
| Training | Both modes had finite nonzero gradients and parameter updates, unchanged base weights, and a checkpoint |
| Reload | Each checkpoint was loaded by a distinct PID on CUDA; mapped core SHA-256 `a80b9cc3939076aba9feb611b33912393afc621240a75975346e77911b65cc20` |
| Runtime | Backend fallback count 0 before/after and during both reloads |
| Cache | Independent true-cold GKD v2 root; 1,978 files after run, 244 JIT shared-object/key signatures within frozen cap |
| Integrity | 48/48 raw manifest files and 13 receipt-linked raw files verified by SHA-256; receipt SHA-256 `3efdc4cbd5104ad15e3e5ec43322a402ab284dc2ff42780191ec9eb8b8e16e25` |

The earlier `188171.79` failure remains recorded. This result does not cover the official 7B/14B BF16 four-GPU DeepSpeed remote Alpaca recipe, generation quality, seq_kd, teacher-server, vLLM, Megatron, Ray, multimodal, multi-turn, or other top-k sizes. There was no Jittor/Swift repository source change for this result, so no personal CUDA code push was needed.
