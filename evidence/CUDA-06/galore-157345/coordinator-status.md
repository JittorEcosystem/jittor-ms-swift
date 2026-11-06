# CUDA GaLore bounded acceptance

Job 157345 completed on RTX 4090 with Slurm exit 0:0. The GaLore integration pytest reported 1 passed and the focused compat run reported 7 passed. Qwen2-0.5B BF16 ran two non-quantized rank-8 GaLore steps. Each step recorded finite nonzero gradients and weight deltas for all 168 target tensors. CUDA fallback delta was 0. The checkpoint receipt lists 16 SHA256 values.

The run installed Jittor and compat from `0a23c241` with the runtime compat overlay `41ebf751` and Swift `ff512877`. Code follow-up was delivered to the personal CUDA branch through `8f88bd3ba2babd82a79854df63f0380c30194a90`.

The acceptance is limited to the tested two-step BF16 configuration. Quantized GaLore, other precisions, and longer trajectories are outside this run's scope.

Original log SHA256 values

- Slurm `e4790a448fd0e7bb8f4070b6d181696236422e0f39447e251346fabc8203bc0f`
- Integration `8ed695b3b6b44e17757cb89ef290eaae57930c3d7f21d98ca4a5549075619ff7`
- Compat `fbab9ec3ad262aa9915e0bcae132bcd85089e1fa3c25c005c129870a44c6a169`
