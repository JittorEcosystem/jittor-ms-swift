# Step 161535.29 — clean root-pin regression

- Pool job/step: `161535.29`, node `cscg-qh08`, 1 GPU (CUDA device 0), COMPLETED exit 0.
- Source: six candidate files plus early root pins in `executor.cc` (`de563465d40e8fadd74b41e31414326c9e35d13acaada3b5292491c8cea08989`); `exec_plan.cc` `b29ea807c6cb95e9169ad0af737af9ef2bef7ac8e4a70b20c8be8367fa367bab`. No failure-only or GDB instrumentation.
- Swift commit `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`; frozen test `tests/deploy/test_logprobs.py::test_pt`, SHA-256 `83bdb395a9dfe64b6cd4c54beb1c12bb5896f3d4a9541d235e25f22a5acf4c93`.
- Loaded `jittor` module came from the isolated root-pin worktree. `jittor_core` was mapped from JITTOR_HOME `cuda20-root-pin-clean-161535`; compiled core SHA-256 `47fb10607ecada4fb726ed8c465e29ab2495a98713ec2693cd817fadc6248ab3`.
- Test passed: non-stream and stream HTTP 200; 2 non-stream and 11 streamed logprob tokens; 55 top-logprob entries; final stream usage 11; one flush-only chunk; fallback delta 0. Pytest reported 1 passed in 396.90 s.
