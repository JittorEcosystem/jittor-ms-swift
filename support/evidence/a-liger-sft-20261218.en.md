# Liger · Qwen2.5-7B-Instruct · DDP · CUDA L1

`tests/train/test_liger.py::test_sft` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA256 `9200f5362d60afcbef92022bceb7d2ecb40e2c6ba55513e3e38954c8c2c8552f`

`Qwen/Qwen2.5-7B-Instruct` · 15 · 15,242,807,272 B · `swift/self-cognition#200`

Each run used two RTX 4090s on cscg-qh04. Both ranks ran the same case with Liger enabled, batch size 2 per device, two accumulation steps and one epoch. Each JUnit report records one pass, zero failures, errors or skips.

| Step | GPU IDs | Rank | JUnit (s) | JUnit SHA256 |
|---|---|---|---:|---|
| 251037.0 | 0,1 | 0 | 59.622 | `e34c9773823ba8bbe419389c7c97f18cc07290fa3c53ab4b02d41c9f068345d2` |
| 251037.0 | 0,1 | 1 | 59.620 | `f9c1a3547426b18e94d10e28ab2abc26d9c72920c66ae5c524744ef11b562526` |
| 276787.0 | 1,4 | 0 | 1006.124 | `746531d39edb7a0651e951aaa16e30689ad5ed3cbc2baf54bd2f226ec57fd227` |
| 276787.0 | 1,4 | 1 | 1005.969 | `5b83cd3239bc0af086673fbc0cc8a2a226bd43205bcab7545487bf84d1c42d52` |

[Jittor fea727d6a](https://github.com/King-Wood-Shen/jittor/commit/fea727d6a351852de61574de861516ffae68dd1a) · Liger Kernel 0.6.5 · Triton 3.6.0

The candidate synchronized external CUDA operands during non-reentrant recomputation. Both ranks reported zero backend fallbacks. To free unreachable training state, the observer ran Python and Jittor garbage collection before inference. It verified that the returned checkpoint at step 25 was the adapter passed to the original inference call. The final logged gradient norm was 2.337956428527832. All 392 adapter tensors were finite and all 196 LoRA B matrices contained nonzero values. Sampled peaks were 23979 and 23221 MiB.

Rank 0 collected the single validation response (39 generated tokens), rank 1 returned an empty list. The compatibility layer warned that data prefetch used a worker thread. The native run warned about NCCL teardown. The candidate reported repeated sampling for the requested dataset size. This records functional execution only. The native receipt lacks the training trajectory and retained checkpoint needed for numerical comparison.

- `adapter_model.safetensors` SHA256 `153b667a45b5b5aa3d3cd4ee8913395056d3d2b14f77fe61ff659758023005b7`
- `self_cognition.jsonl` SHA256 `e7b66784f02361cfa0ad4635dae12c0f810d197c22ac89a4b7837195dc4b7b23`
- `raw.log` SHA256 `67413a48ca3e9fd1b89aa137dcc70a40d92ddd83dc4d078463f27e919fa47e63`

## Independent CUDA state readback

Step `278355.0` used one RTX 4090 (GPU 6 on cscg-qh04) for 00:07:04. Jittor `e158a7fdc` reused checkpoints at steps 25. For each checkpoint, 11 file hashes matched. The check reconstructed 392 CUDA parameters in archive order and restored 784 AdamW moment tensors, checking device, dtype, finiteness and values. Optimizer steps, scheduler counters and learning rates for both groups matched. The fallback count was zero.

Each of the two ranks saved two CUDA RNG states. Each was mapped separately to logical GPU 0. Python, NumPy, CPU and CUDA states matched, and restoring twice reproduced 32 CUDA samples byte for byte. Distributed resume remains untested. The check did not establish the mapping from parameter names to optimizer slots, validate the schedule formula or resume the full model. Acceptance levels remain unchanged.

Receipt SHA-256 hashes

- `checkpoint-25.json`  `5445da53585b0c4ba546a1d3cf079e2cb70d0899a2380b4cc3eb0d0cd7faf09f`
- `rng.json`  `5fcd9d6fdaf0a2a88c131cf021f64178179a74502a94578cce9537beb326e808`

## Fixed prefix with a shared adapter

`tests/train/test_liger.py::test_sft` at upstream `ff512877`. Native step 287366.0 and Jittor d4629a74c step 291564.0 used Qwen2.5-7B-Instruct revision 16c17498, the same checkpoint-25 adapter, BF16 and math SDPA. The candidate took 799 seconds on one RTX 4090 on cscg-qh06. With 69 fixed input tokens, all 36 intermediate tensors and 39 × 152,064 scores matched exactly, including top tokens and zero positions. There was no backend fallback. Both runs selected the historically sampled token at 33 of 39 positions by argmax. This checks fixed-prefix inference only. Free sampling and independent distributed training parity remain unverified. Acceptance levels are unchanged.

- 291564.0 report.json SHA-256 `0b6515f5e4744970f6d1fbeb39fee457c027c32a96ad814696ad44fa0fd2f7a5`
- 287366.0 / 291564.0 scores (.npy) SHA-256 `66fd08a71d23b287349559f720c7743243ee0391a14cb0347acd631c7839d0f4`

## Single draws from fixed probabilities

Step 292841.0 took 411 seconds on one RTX 4090 (GPU 4, cscg-qh04). Native Transformers 4.56.2 applied the base model sampling configuration to the fixed-prefix scores above to produce a shared FP32 probability matrix. Native PyTorch and Jittor d4629a74c each drew one token per row starting at seed 42 and offset 0. All 39 tokens and all 40 RNG states including the initial state matched. The final offset was 156, with zero candidate fallbacks. Both runs differed from the historical generation at four positions. The draws did not feed subsequent inference steps, so this check does not establish free generation or training parity.

- native.json SHA-256 `29ef9f05e309cd007e844ed994d47f90deddc33f44e177780407268ece2e5eb1`
- candidate.json SHA-256 `691ee87bf3e877452221b62d77bfeda165b06e0298cf7de8b1d66b9591789e4f`
- probs.npy SHA-256 `b97c8dc1cd6d559c76b59199904a4ad7d6ac1bdac392510f69a94efa0109636d`
