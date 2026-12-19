# Qwen2-7B eval_strategy · CUDA L1

`tests/train/test_sft.py::test_eval_strategy` · MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA256 `ec4842aba0f418e9329802be7f67d0ad77c49f7223d0010fd2c93ec15306ddf3`

`Qwen/Qwen2-7B-Instruct` · `39693e977abe9d530648468641ad032a02ba93f7` · eval_strategy='no'

The original test trained on 100 Chinese and 100 English Alpaca GPT4 examples (revisions `30822d2` and `98c70d6`) with a validation split of 0.01. Both runs used one RTX 4090 each and reloaded their final adapter for inference. The offline resolver verified the assets. All test code and assertions stayed unchanged.

| Step | Host | Runtime | Updates | JUnit seconds | JUnit SHA256 |
|---|---|---|---:|---:|---|
| 274311.0 | cscg-qh04 | PyTorch 2.11.0+cu130 / Transformers 4.48.3 | 25 | 47.603 | `d66539bc2f0eca2daf0919ce87ad9de12dfdb5e56a381f5188b9f2379f17ec5b` |
| 275566.0 | cscg-qh04 | [Jittor](https://github.com/King-Wood-Shen/jittor/commit/f4302a8f1ba151e889bd257f713a2522d0d95c28) / Transformers 4.56.2 | 25 | 1774.859 | `2dcd379ce919ea742bcb93abe6e14f9a0715a1e3d839775492b3d6d9c960f25d` |

Both Slurm steps exited successfully. Each JUnit report has one pass, no errors, failures or skips. The Jittor runner recorded zero backend fallbacks and identical hashes for all 532 Swift source files before and after execution. Both runs answered 2 in interactive inference, using different wording. The candidate prefetched batches with one worker thread. The earlier candidate 275470.0 exhausted memory during reload. The offline resolver in this run collected unreachable Python objects and released unused Jittor allocations before reloading the model in the same process. GPU memory in use dropped from 18,626 to 666 MiB. This result covers the functional flow only. Numerical parity, recovery and performance remain unverified.

| Step | Final adapter SHA256 | Run log SHA256 |
|---|---|---|
| 274311.0 | `e90846b67eb5f8f85e519de3b8f709f8a3967895a506548f2410ed8985e2d348` | `04d62fa4ebf911b1f569674d452ea64eae21da377412ce7f3f113bc956f279d1` |
| 275566.0 | `9673f317f7844d122a5b0180df6610937bfda9147648f36620bb826c4158ace6` | `c700e5c0d51f6892c1ec6ac4aa62c384bb0f01b4330a462714416a8cf499d445` |

## Reload in an independent process

Step `278321.0` used one RTX 4090 (GPU 3, cscg-qh04). Both checks took 19 min 10 s in total. Jittor `f4302a8f1` reused checkpoints 5, 10, 15, 20, 25 from `275566.0`. Five file hashes and the training step matched for each archive. All 392 adapter tensors were finite and every tensor changed between consecutive archives.

A separate process loaded the step-25 adapter and ran the original test's final inference statement. The answer to the same addition question remained 2 with different wording. All 532 Swift source hashes remained unchanged and the fallback count was zero. The check covered adapter reload only. It did not restore the optimizer or resume training. L1 is unchanged.

Receipt SHA-256 is `30d07072849997b51e1a227c0ff683dafc862c62c1d708dbe4f217f6d2b27058`.

## Matched Transformers version

Step 279188.0 used one RTX 4090 on cscg-qh06 for 134 seconds. The native run used Transformers 4.56.2, PEFT 0.17.1 and Accelerate 1.10.1 and stopped after the original training call. It reached step 25, matching the candidate. We reused candidate checkpoints from 275470.0 and skipped inference.

All 392 adapter tensors at each checkpoint matched by name, shape, dtype and zero mask. All were finite and each had at least one differing value. Relative error is the Euclidean norm of the difference divided by the native adapter norm. This comparison does not establish matching initialization, batch order or gradients. Training L2 remains open.

| Step | Relative error | Maximum absolute difference |
|---:|---:|---:|
| 5 | 0.02045063 | 0.00090864 |
| 10 | 0.02641616 | 0.00140443 |
| 15 | 0.02899506 | 0.00155938 |
| 20 | 0.02974228 | 0.00164953 |
| 25 | 0.02983117 | 0.00166403 |

SHA-256 (`receipt.json`) `cb2b9443a9f7fe126ebb06d48afcce12b9f83f854a5da51c2d85ae976d46bc74`
