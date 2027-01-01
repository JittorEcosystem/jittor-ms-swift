# CUDA sequence packing with Qwen2 0.5B

The native 7B run of `tests/train/test_packing.py::test_llm` ran out of memory in 252170.0. Both substitute runs used Qwen2-0.5B-Instruct, reduced the microbatch from 2 to 1 and increased gradient accumulation from 4 to 8. They retained length 4096, FlashAttention, three epochs, LoRA merging and inference on the validation set. Preflight hashes matched for 1,989 training and 11 validation records.

| One RTX 4090 | Updates | Eval loss | Eval token accuracy | Inference progress after merge |
|---|---:|---:|---:|---:|
| PyTorch 327116.0 | 21 | 1.674368 | 0.577129 | 11/11 |
| Jittor 327240.0 | 21 | 1.674305 | 0.576534 | 11/11 |

Each backend passed one JUnit case and recorded hashes for both the adapter and merged weights. Across the trainer histories, maximum absolute differences were 0.000498 for loss and 0.002757 for gradient norm. Learning rates matched. Jittor recorded zero backend fallbacks. Its data loader reported prefetching with one worker thread in place of a worker process.

This record covers the substitute workflow only. Generated text quality, per-parameter gradients and training recovery remain unverified. The 7B case remains open and official counts are unchanged. [Sanitized evidence](packing-327240.json)
