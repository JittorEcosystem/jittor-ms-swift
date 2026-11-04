# LISA representative validation

Qwen2-0.5B FP32 seed42 public LISA for three steps: two active layers switch each step, inactive layers unchanged, fallback0. Retained2361 fields pass the user-approved parameter gate0.02; original five failures at0.005 remain.

User-approved post-hoc protocol review of retained results, not an implementation fix or retraining. Original Slurm FAILED and strict failures remain. Limited to seed42/three steps, not three seeds, other models, precisions, resume, multi-GPU, performance or the current global507742d pin.

Protocol change: userMessage01a1a473-112b-7313-87c3-c3de734f2d9d; commit after repository checks: userMessage01a1a475-561c-7a92-94a5-8f504ee8d7ac.

[Exact configuration and artifact hashes](../support/accepted-configurations.json). Source probes and historical reproduction scripts: tools/task_lisa/. Raw arrays/logs remain outside this repository.
