# Public Swift DFT four step CUDA / 公开 Swift DFT 四步 CUDA

Status / 状态：**Validation passed / 验证通过** for the bounded adapted configuration below. Formal 151 item count remains 41/151.

| Evidence / 证据 | Result / 结果 |
| --- | --- |
| Slurm | `188171.74`, cscg-qh13, actual 1 GPU, `COMPLETED 0:0` |
| Strict test | JUnit 1 passed, 0 failed, 0 errors, 0 skipped; strict process exit 0 |
| Adapted configuration | Public Swift full SFT with `enable_dft_loss=True`, Qwen2-0.5B, BF16, four optimizer steps on one CUDA GPU |
| DFT and optimizer | Four DFT branch events, maximum branch error `5.21540641784668e-08`; four nonzero gradient events, parameter update and checkpoint at step 4 |
| Reload | Fresh process loaded checkpoint-4; all 290 parameters on CUDA:0 and q_proj values match checkpoint |
| Fallback | Training before/after 0/0; reload before/after 0/0 |
| Cache | Full root 1701 to 1702 files; no new JIT signature, changed or removed existing file. The one new file is an empty ModelScope dataset lock. |
| Code delivery | Jittor fix ordinarily pushed to `King-Wood-Shen/jittor:cuda` at `12895a50b7c49edb57367398d3d31aaa74e7e8d8`; not merged into its main |
| Frozen request | SHA-256 `943cb0b01ce17eefcc32a48420ec77fd686f8aea0541e5a0d4b5692987b92088` |
| Original terminal report | SHA-256 `8b37a128e6b919941047edbfbf7118128461f42a126e1982d7ea88df00ff0bad` |
| Raw JUnit | SHA-256 `0a39987d3f82998243ee5c99f2a1023b3052480a3e067f9f76255a8ebbc8b4c1` |
| Raw runtime and reload | SHA-256 `833140ddbd882de295a386258b067a8840aced78d88de734b904a91576f9a1c9` and `6592c76699ff6a538c826f9bb721177faf1cb518db5663731a512149c398a03a` |
| Checkpoint weights | SHA-256 `d7db4b4a9e1216bb1d7b4f2bc1423968c375efcf65946c48e01de4c434e01f8a` |

Raw evidence is retained under `workers/boft/dft-readiness-v11r7r12-strict/receipts/step-188171.74` in the server state. The original failures at `.58`, `.60`, `.69`, and `.71` remain recorded.

This result does not cover the official Math-1.5B/Numina/80GB recipe, multi GPU execution, or full formal catalog acceptance.
