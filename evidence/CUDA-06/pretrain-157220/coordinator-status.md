# CUDA-06 pretraining smoke result

Job 157220 completed with Slurm exit 0:0. The local-fixture adaptation of `tests/train/test_pt.py::test_pretrain_minimal` reported 1 passed on CUDA, reached step 2 and saved checkpoint-2. The job reported fallback count 0.

Executed test source: `1f4afb100d0ee2ff1b4387bfebad67181ac1a949`. The installed integration reused the job 157176 environment at `fc5bc2c2d4a07267b0a91e5c3272dbca7388e2fe`. The runtime identity supplement (job 159113) recorded Jittor core and compat `507742d6` and Swift `88d7279` for that environment.

Both training steps reported NaN gradient norms. Training and evaluation losses were finite, and post-run inspection found 336 finite adapter tensors. This record covers the smoke assertions only. Gradient validity and effective parameter updates remain under investigation.

Original log SHA256 values

- stdout `255adf0ccdea7e14e042bf3a06af6696af0f2763b14d867960c05dd277cd5674`
- stderr `223b088de6c2fb849a02ff5196196e3fe0508c7d3d01e69743a3c3f822631dcd`

## Follow-up gradient and AMP comparison (2026-11-06)

A same-checkpoint/fixture one-step follow-up (job 159269) measured 306/336 non-finite pre-clip gradients; the independent FP64 norm and clip return were NaN, and all LoRA-B tensors stayed zero. Parameter-order capture identifies layer 0 `q_proj.lora_A` and `q_proj.lora_B` as the first named non-finite gradient leaves.

The CUDA-17 RMSNorm AMP preservation overlay was then applied to an isolated copy of the hot site. With `fp16=true` (job 159278), the same 306/336 gradients remained non-finite and all 168 LoRA-B tensors stayed zero. With only `fp16=false` changed (job 159322), all 336 gradient tensors were finite, independent FP64 L2 was 37.0433559, clip return was 37.0433540, and all 168 LoRA-B tensors had nonzero updates. Both jobs reused the exact same model and fixture, completed one step, used one RTX 4090, and observed zero backend fallback.

This localizes the failure to the fp16-enabled training path in this configuration. The CUDA-17 RMSNorm-specific change alone does not repair it, so the same root cause is not established. Further tracing must identify the first non-finite activation/backward operation within autocast. Full raw logs, receipts, execution scripts and overlay hashes are in `support/evidence/CUDA-06/pretrain-gradient-amp-159278/`.
