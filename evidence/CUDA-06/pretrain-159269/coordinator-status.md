# CUDA pretraining gradient diagnostic

RTX 4090 job 159269 completed with Slurm exit 0:0 and one diagnostic pytest passed. It reused the model and fixture from smoke job 157220. The diagnostic confirmed a training failure: before clipping, 306 of 336 gradient tensors contained non-finite values. Both the independently computed FP64 L2 norm and the clipping return value were NaN. All 168 saved LoRA-B tensors remained zero. The fallback count was unchanged, as enforced by the runtime context at exit from an initial count of zero.

The original smoke test passed its frozen assertions. Effective training updates remain unverified, and root-cause work continues.

Original stdout SHA256: `4e274777d0b5b4d6b66c54a7b0b25b5e4c84fba357ce23c4091f7322f51a0e6a`.
Original stderr SHA256: `a052339a55c73b0c77a094545d9ffa8a03156259a381eac9a205b2f2aaffe750`.
