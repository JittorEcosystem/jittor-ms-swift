# Qwen2-0.5B · CUDA checkpoint resume

`tests/train/test_sft.py::test_resume_from_checkpoint` · `ff512877` · Qwen2-0.5B · Transformers 4.56.2 · PEFT 0.17.1

[Official tests and earlier evidence](a-sft-originals-20261208.md) cover the unchanged PyTorch and Jittor originals (234525.0 and 244238.0), including training, resume and inference (L1/L3). Step 278277.0 on one RTX 4090 at cscg-qh04 compared the same step-10 adapter on 26 tokens. All 151,936 last-position logits matched exactly. The original comparator receipt has SHA256 `fe5a4250bf70d8ae5a55cd0a867b0f93c4d62801801ad37989a742fdc511d78e`.

The additional training comparison below completes L2 for the resumed segment. L4 does not apply. Only the successful native phase (exit 0) of 304670.0 on cscg-qh04 was used. The step failed when the old candidate lacked SummaryWriter. The replacement candidate on cscg-qh13 (306843.0, 1,333 seconds) read back 13 TensorBoard events. RNG conversion preserved Python and NumPy states, verified 4,096 CPU draws and the final cursor, and restored CUDA seed 42 at offset 17,568. This evidence is limited to the verified checkpoint conversion path.

Native step 304670.0 and candidate step 306843.0 each used one RTX 4090. The trainer restored the step-5 checkpoint after RNG file format conversion. No per-batch offset was set manually. All 336 initial adapter tensors, 1,008 optimizer states, 20 microbatch inputs and CUDA RNG states before and after each microbatch matched exactly. The candidate completed five updates without fallback.

| 对照 / Comparison | 最大绝对差 / Max absolute error | 超差元素 / Outside atol=rtol=0.01 |
|---|---:|---:|
| 20 losses | 0.00153655 | 0 |
| 20 × 336 gradients | 0.00469971 | 0 |
| 336 final adapter tensors | 0.00004727 | 0 |
| 336 optimizer steps | 0 | 0 |
| 336 first moments | 0.00036553 | 0 |
| 336 second moments | 0.00000642 | 0 |

At 54,738 gradient positions only one value was zero. The scheduler metadata differed in verbose and _is_initial. The collection JUnit records numerical sampling only. The separate same-card frozen forward check passed in 278277.0.

Candidate collection report SHA256 `f5dbc1d97eb4e4cda9db7540a9578477b799e17956deb9af8eaf2085fdb21f9d`.
