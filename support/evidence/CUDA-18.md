# CUDA-18 bounded InternLM2 reward inference and serving

## Accepted configuration

- Model: `Shanghai_AI_Laboratory/internlm2-1_8b-reward`, ModelScope revision `eba9b5440705a17171b98e729ffa4596b92f6885` (14-file snapshot; original manifest total 3,400,813,975 bytes).
- Runtime: job `151817`, `COMPLETED 0:0`, partition `s1`, one NVIDIA RTX 4090 on `cscg-qh04`, CUDA 13.0 driver stack, Python 3.11.15; native Torch `2.11.0+cu130`; Jittor and compat `2.0.2`; ms-swift `4.5.2`, upstream source `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`, integration source `0a23c2410cf3571e15200466b4caf4019f90d8cf`.
- Precision and model: FP16, 1,699,581,952 parameters; native and candidate parameters were verified CUDA-resident.
- Input: one fixed two-message conversation from the upstream reward-model demo. One direct inference and one HTTP completion were executed.

## Numerical and protocol results

| Path | Score | Evidence |
|---|---:|---|
| Native PyTorch CUDA direct | `0.489501953125` | `oracle.json` |
| Jittor CUDA direct | `0.48905426263809204` | `candidate.json` |
| Jittor-backed HTTP response | `0.48905426263809204` | `client.json` |

Native/Jittor absolute difference: `0.000447690486907959`, accepted by the comparator's existing `atol=0.005, rtol=0.005`. Direct/HTTP absolute difference: `0`, accepted by `atol=1e-5, rtol=1e-5`. Both candidate and server fallback counters remained `0`. The HTTP API returned a nonempty model list, one finite choice and usage (`39` prompt, `1` completion, `40` total tokens). Job `151817`'s comparison is `pass`, all 15 checks true.

This is a bounded result for the stated snapshot, FP16, one fixed input and one GPU. It does not establish task-wide, multi-model, concurrent-load, throughput, multi-GPU, training or full-library support. The task's broader official-example status remains governed by the existing source and test gates.

The first attempt, job `151793`, produced the same candidate and HTTP score but ended `FAILED 1:0` because the service runtime report was not persisted during shutdown. It is retained as failed diagnostic evidence and is not included as a passing run. The corrected shutdown handling passed in job `151817`.

## Source and evidence identities

- Source commit from the task branch: `530c8c94e496005c997222f6ad3bac316297c74`.
- Demo source SHA-256: `dcd18efb188cfa89a45ae6bffc08c09c482a6187eb2b8dd41e6ee3479939bf42`.
- HTTP server source SHA-256: `3f3ce881a46f5ebcb8d5ee6a203266dd90a86b011d080f0ffb20f41499451543`.
- HTTP client source SHA-256: `c718a12b4b1eab34cf0c76dcd3a077b66be92ff5e7ae5066d63f1636193b3b16`.
- Comparator source SHA-256: `e8efbbc7153af4c7f26578e7fbbafe38e6e07765f55f5b36a29c7ed3af3f4da2` (`compare_reward_serving.py`, alongside this file).
- Final candidate JSON SHA-256: `3bee14fc2f59193e45a1f428db5b79c8be3d1bb3e4dc25da2fadc682caec385d`.
- Native oracle JSON SHA-256: `b7cc1490be9d8e2191e4db70093e731f1f49247ed5a5453d752f8d4b7d2a99c2`.
- HTTP client JSON SHA-256: `6f43f3c73717644fb0cf1a40db1fcccd71081e683c1514d3814209c3a68f713d`.
- Server runtime JSON SHA-256: `b9989b7aa16c6aaca383598fee872c06ea35f950376f837a762cd26d031b3b28`.
- Comparison JSON SHA-256: `51f9659042fc86f02b97ada0bf2e0a5cbfb0f625f24cd2e106fbdbe0e42cea45`.
- Model manifest SHA-256: `7a6afbfb035dcd5b30130200d4d42aeda078b252ccf19821dc1b8b8469d6277c`.

The JSON files and full Slurm logs remain in the local task evidence archive; the model snapshot and task-only tokenizer overlay were removed after verification and consumer checks.
