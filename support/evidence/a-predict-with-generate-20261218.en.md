# Qwen2-7B generation during training evaluation · CUDA L1

`tests/train/test_sft.py::test_predict_with_generate` used MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`, source SHA256 `ec4842aba0f418e9329802be7f67d0ad77c49f7223d0010fd2c93ec15306ddf3`. Offline resolution verified hashes for `Qwen/Qwen2-7B-Instruct` revision `39693e977abe9d530648468641ad032a02ba93f7` and English Alpaca GPT4 revision `98c70d6`. The test kept all 400 samples, the 0.01 validation split, packing, length 512, FlashAttention, batch size 2, gradient accumulation 4 and original assertions.

Native `274394.0` and candidate `275414.0` each used one RTX 4090 on qh04. Slurm device isolation kept a single GPU visible even with the script's 0,1 setting. Each JUnit report shows one pass and zero failures, errors or skips. Native PyTorch 2.11.0+cu130 with FlashAttention 2.8.3 completed 16 steps in 87.140 pytest seconds, JUnit SHA256 `49356bceba8bee0eeb5d12ebba2564c73b50497a9cd87e503e96b676e6b688b7`. Jittor 2.0.2 with Transformers 4.56.2 completed 17 steps and four generation evaluations in 2517.245 pytest seconds, JUnit SHA256 `a3eba0799cd53991c8d28f4194ea1f5d2a13367cb2bb2dcb7e05e050fdcfd845`.

The private recipe identifies the transpose and stride changes by `e756bae2c`. The runtime archive also includes clipping and operator registration from baseline `1514f4c1a`. All 3,475 tracked files matched [combined commit 459e89c13](https://github.com/King-Wood-Shen/jittor/commit/459e89c137e82ba0beb811d1e633e97b9b94769b). The candidate loaded the real FlashAttention CUDA extension with auto_flush_ops and async_flush_ops both set to zero. Warnings concerned threaded data prefetch and a deprecated jieba dependency.

**The outer job exited 124.** Before timeout the official runner recorded passing setup, call and teardown, exit code 0, matching hashes for 532 sources and zero fallback counts before and after execution. Official report SHA256 `8c02337b7fb2bf084a61e33b0aa275a0441971e0a49938eb972ad04ce2b02a84`, separate receipt SHA256 `c8cf24949094c990ea98c8063bf8891cd0a48e8bdf758631a3624e19dd0c4d6c`. Slurm marked the Step failed and the final output inventory was unavailable. Archives for steps 5, 10 and 15 were independently verified. Step 17 weights remain unverified. This covers only the completed official API calls. Training step counts differed. L2, L3, performance, default configuration and full acceptance remain open.

## Independent CUDA state readback

Step `278353.0` used one RTX 4090 (GPU 6 on cscg-qh04) for 00:06:47. Jittor `e158a7fdc` reused checkpoints at steps 5, 10, 15. For each checkpoint, 11 file hashes matched. The check reconstructed 392 CUDA parameters in archive order and restored 784 AdamW moment tensors, checking device, dtype, finiteness and values. Optimizer steps, scheduler counters and learning rates for both groups matched. The fallback count was zero.

Every adapter tensor changed between consecutive checkpoints. Step 17 and RNG restoration remain unverified. The check did not establish the mapping from parameter names to optimizer slots, validate the schedule formula or resume the full model. Acceptance levels remain unchanged.

Receipt SHA-256 hashes

- `checkpoint-5.json`  `c57ac58015da251de08f29e60cf0bbe506a31053aae93a98dd848f1128528911`
- `checkpoint-10.json`  `27b4fbd5f109cb441881c4005c52162365e81c44a03be7f4486f3d6a031a5278`
- `checkpoint-15.json`  `103b9a179710e4447734aae985166c044a71da6df4e124f350d7222d844aa46e`

## Training checkpoints under Transformers 4.56.2

Step 279225.0 used one RTX 4090 on cscg-qh04 for 176 seconds. It captured native training with PEFT 0.17.1 and Accelerate 1.10.1 and reused the candidate artifacts from 275414.0. Both reached step 17. Steps 5, 10 and 15 matched all prompts and labels. Exact responses matched on 2/4, 3/4 and 4/4 respectively. The step-15 prediction files had identical SHA-256 hashes. No candidate step-17 archive was available.

Each archived pair matched on the names, shapes, dtypes and zero masks of all 392 finite adapter tensors. Every tensor had at least one differing value. Relative error divides the Euclidean norm of the difference by the native adapter norm. Initial parameters, batch order and gradients remain unverified. Training L2 remains open.

| Step | Relative error | Maximum absolute difference |
|---:|---:|---:|
| 5 | 0.00555863 | 0.00086463 |
| 10 | 0.00618532 | 0.00118360 |
| 15 | 0.00630941 | 0.00122340 |

SHA-256 (`receipt.json`) `72eadf4a02acfceafe2cef48d47019e5179a2efa671accd5e90814ed87096ace`
