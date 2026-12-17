# Group A: low-disk arange component validation

Home has 4.8GiB free, below the unchanged 18GiB one-step SFT archival gate. SFT is deferred. Public arange dtype validation requires no model download or checkpoint. This is component evidence, not official GPTQ model L2 acceptance.

- Step 265729.0: qh06, one RTX4090, 16 seconds, COMPLETED 0:0. Genuine independent Torch passed all 32 CUDA dtype/value contracts without skips or Jittor imports.
- Mac ARM64 CPU: the same three Python files passed 88 factory and 31 adjacent dtype tests on a baseline containing the Mac ABI fix. One overlaps, yielding 118 unique tests. Native Jittor arange remains int32, public Torch arange int64, with identical values and zero fallback. Component regressions only.
- Step 265697.0: qh04, one RTX4090. Cold compilation succeeded; evidence plugin registration then failed due to an incorrect hook parameter name. Zero tests executed. Only the runner signature changed; actual Pytest 7.4.4 plugin registration passed offline on the server. Production source is unchanged.
- Job 266440: one RTX4090 requested, PENDING/Priority at this snapshot; no actual Step or allocated GPU count. It retries only the 87 missing CUDA factory regressions.

The native Goal remains blocked and its API cannot resume it. Execution continues under the explicit user request without falsely completing the goal. Official counts remain GPU43 complete/65 remaining and CPU14 of22 complete. Source publication awaits Candidate CUDA results. [Machine evidence](a-arange-low-disk-component-progress-20261215.json).
