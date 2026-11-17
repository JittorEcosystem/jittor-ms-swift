# CUDA17 BF16 linear and convolution boundary · 188171.90

**Validation passed / 验证通过** for the bounded original CUDA node below. This is supplemental result 42; the formal baseline remains **41/151**.

| Evidence | Verified result |
| --- | --- |
| Slurm | `188171.90`, cscg-qh13, actual 1 GPU, `COMPLETED 0:0`, elapsed 00:01:12 |
| Source | Isolated Jittor/compat `7e53de62178abddc6f3fac0bde04a6a820baff67`; 22 frozen source/install entries verified |
| Original node | `compat/tests/torch/test_torch_amp_boundaries.py::TestAmpBoundariesCUDA::test_fp32_linear_and_convolution_bias_keep_bfloat16` |
| Strict test | Original FP32 fixed tensors under BF16 autocast: linear, conv2d and conv_transpose2d yielded BF16 CUDA outputs exactly 99840; FP32 CUDA input/weight/bias gradients met the original finite, exact-value and convolution rtol=0.01 assertions |
| JUnit | 1 passed, 0 failed, 0 errors, 0 skipped; pytest and runner exit 0 |
| Runtime | Backend fallback 0 before and after; mapped CUDA core SHA-256 `4893c4b57cce80ff4fe24aa4eca08a36f90f55661a4f0e4c66e4a99d193ae9a8` |
| Cache | Same-key incremental JIT: 64 files in 16 complete `.cc/.so/.so.d/.so.key` groups; only `jittor.lock` changed, no removed or unexpected files; core unchanged |
| Integrity | Six raw files independently verified by SHA-256; terminal receipt SHA-256 `4e9748ffe5794a295ef1c807857a4a4f31501da3e95c71766aa6667c56177fed` |

Raw evidence: `/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/T04-BF16-LINEAR-CONV-20261117/v3/runs/188171-90`. The earlier `188171.87` runner failure remains recorded; its test never started. This result does not cover merged 140ad source, checkpoint serialization, optimizer training, FP16 autocast, other shapes or GPUs, or the full formal 151 acceptance. No Jittor/Swift source file changed for this result, so there is no personal CUDA code push.
