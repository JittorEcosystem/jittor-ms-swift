# Official unit test rerun status (2026-12-13)

Snapshot at 11:41 China Standard Time. [Official unit test progress](validation.en.md#fully-accepted-unit-tests) · [December 12 snapshot](validation-status-20261212.en.md)

Of 634 collected cases, 204 are fully accepted, including 103 CUDA cases and 101 CPU or host cases. Since the 197-case report, seven CUDA cases have reached full acceptance: four SDAR cases, one Reward export, minimal pretraining, and LoRA SFT. [Deduplicated acceptance inventory](../support/accepted-unit-nodes.json)

| Case | Verified status |
|---|---|
| Training evaluation | PyTorch `260806.0` and Jittor `260840.0` each used one RTX 4090. Original L1 and training workflow L3 passed. L2 and applicable performance acceptance remain open. [Evidence](../support/evidence/a-operator-localization-20261212.en.md) |
| GPT-OSS 20B | `260931.0` used one RTX 4090. The original pytest JUnit reported one pass, while the Slurm Step ended with `FAILED 1:0`. The acceptance script failure is under investigation. |
| Qwen2.5-Omni audio | Independent PyTorch baseline `260902.0` passed on one GPU. Jittor `260912.0` hit its host memory limit while loading the checkpoint. Single-GPU rerun `260927.0` increased only the host memory request and was still running at the snapshot. |
| Ovis2 | Same-input diagnostic `260919.0` used one RTX 4090. Input pixels matched bitwise, with 67 different argmax results among 1,280 vision tokens. The follow-up first-layer trace `260934.0` and native reference `260936.0` are single-GPU diagnostics. Original-test acceptance remains open. |
