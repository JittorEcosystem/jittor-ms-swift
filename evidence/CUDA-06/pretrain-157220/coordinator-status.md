# CUDA-06 pretraining smoke result

Job 157220 completed with Slurm exit 0:0. The local-fixture adaptation of `tests/train/test_pt.py::test_pretrain_minimal` reported 1 passed on CUDA, reached step 2 and saved checkpoint-2. The job reported fallback count 0.

Executed test source: `1f4afb100d0ee2ff1b4387bfebad67181ac1a949`. The installed integration reused the job 157176 environment at `fc5bc2c2d4a07267b0a91e5c3272dbca7388e2fe`. The runtime identity supplement (job 159113) recorded Jittor core and compat `507742d6` and Swift `88d7279` for that environment.

Both training steps reported NaN gradient norms. Training and evaluation losses were finite, and post-run inspection found 336 finite adapter tensors. This record covers the smoke assertions only. Gradient validity and effective parameter updates remain under investigation.

Original log SHA256 values

- stdout `255adf0ccdea7e14e042bf3a06af6696af0f2763b14d867960c05dd277cd5674`
- stderr `223b088de6c2fb849a02ff5196196e3fe0508c7d3d01e69743a3c3f822631dcd`
