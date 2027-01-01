# CUDA channel loss with Qwen2.5 0.5B

The original `tests/train/test_channel.py::test_channel` requests Qwen2.5-7B-Instruct and a local `channel.jsonl` that was unavailable. Both runs used Qwen2.5-0.5B-Instruct and the same synthetic dataset with 500 general and 500 math examples. They retained packing, length 128, FlashAttention, the ZeRO-2 setting and evaluation every five updates.

PyTorch 326464.0 and Jittor 327043.0 each used one RTX 4090. Each passed one JUnit case, completed 93 updates in three epochs and recorded an adapter hash. The candidate recorded zero backend fallbacks and reported data prefetching with one worker thread in place of a worker process. We compared all 19 training records and 19 validation records at matching steps. The last two value columns below give the largest absolute difference across validation records and the step where it occurred.

| Validation metric | PyTorch at 93 | Jittor at 93 | Max abs. diff. | Step |
|---|---:|---:|---:|---:|
| eval_loss | 0.05553461 | 0.05348678 | 0.00206256 | 55 |
| eval_loss_general | 0.09197480 | 0.08849129 | 0.00348351 | 93 |
| eval_loss_math | 0.00001743 | 0.00001959 | 0.00023458 | 30 |
| eval_token_acc | 0.97014925 | 0.97014925 | 0.02238806 | 45 |

This comparison describes the substitute workflow. It leaves the original 7B case, full gradient parity, multi-rank sharding and training recovery unverified. Official counts are unchanged. [Sanitized evidence](channel-327043.json)
