# CUDA-20 delivered-source and ancestry verification

Checked 2026-11-08 with no GPU allocation or model/test run.

## Runtime source SHA-256 versus delivered source

Parsed the six-file `sha256sum` section from each actual `runtime.txt` archived for steps `161535.29` and `161535.30`. Each file hash matches byte-for-byte between both runtime records, the local delivered commit tree, and the `cuda` branch file blob fetched from `King-Wood-Shen/jittor`.

| File | .29 and .30 runtime SHA-256 | Remote branch Git blob |
|---|---|---|
| `src/core/exec_plan.cc` | `b29ea807c6cb95e9169ad0af737af9ef2bef7ac8e4a70b20c8be8367fa367bab` | `f03a967305e1522057edf4cc3c60164d39c984fd` |
| `src/core/exec_plan.h` | `4fc0c6c7b9070ce50bd3c03f396c593ed20d12015807b40383febc266260c0b7` | `cbd10db404bd29755a05bbbac38f71af141a9fc3` |
| `src/core/executor.cc` | `de563465d40e8fadd74b41e31414326c9e35d13acaada3b5292491c8cea08989` | `f9cfb712081065aea05a7f316f3cf3e40966d304` |
| `src/core/fused_op.cc` | `9d48d06b20744593b1f5713d6ca1c0fea1aad23c927d3b0279a8c539be42555e` | `732f48b324d501a725ac2cf80edfdbe24e09319c` |
| `src/core/node.cc` | `87d9aac8e6732f5bc7ee075a5fa814a26afb527e1035623187f4d37c977552e8` | `5ba680275a299f4980785f29fd1055a31ca7a386` |
| `src/core/node.h` | `1c6477b2719d8a44ed6f706109dd357ac043138e25ad318808810326b0480d07` | `01f0b6b027fa03daa2901c74202846cf1c85206b` |

The remote blob IDs above were fetched from the `cuda` branch and match `git rev-parse HEAD:<path>` for the local delivered tree. The six source SHA-256 entries parsed from `.29` and `.30` `runtime.txt` exactly match the table. Both runtime logs also record source base `fa124604ffbca11ec2236b647d0725621d5b1298` and identical six-file patch SHA-256 `334a1bf6974dcab657b6ef1ba09af1563ca8cd15031c243bc0b263e72121d84b`.

## Preserved ancestor and exact change set

- Remote commit: `ac3517c906de348f3ac84cf118121c187346b087` on `King-Wood-Shen/jittor:cuda`.
- Preserved commit: `2f9748591403f8a740b358d3c3b0a8a998e720bf` (CUDA-17 checkpoint AMP fix).
- The remote ref update used expected old SHA `2f9748591403f8a740b358d3c3b0a8a998e720bf`, no force. The remote compare reports base `2f974859...`, merge-base `2f974859...`, ahead 2, behind 0. The created merge commit has the preserved commit as first parent and source commit `9428b1330d81badd9916a77d9c6f5f3f7143ffdd` as its other parent.
- Remote diff from `2f974859...` contains exactly:
  - `src/core/exec_plan.cc`: +151 / -55
  - `src/core/exec_plan.h`: +34 / -2
  - `src/core/executor.cc`: +82 / -5
  - `src/core/fused_op.cc`: +52 / -1
  - `src/core/node.cc`: +117 / -2
  - `src/core/node.h`: +27 / -0
- Local delivery worktree DAG independently shows merge commit `7e710a24729b021f3fd66ae8396b4556a40d36a4` with parents `28e71366a0eb1cdf8b9bd150aba7938338f76bc9` and `2f9748591403f8a740b358d3c3b0a8a998e720bf`.

## Evidence locations

- Original per-run runtime logs and archive checksums: `attempt-step-161535-29/` and `attempt-step-161535-30/` in this staging bundle.
- Full original attempt archives: `../test-run-lifetime-handoff-v5/attempt-step-161535-29-root-pin-clean-pass/` and `../test-run-lifetime-handoff-v5/attempt-step-161535-30-root-pin-clean-repeat/`.
- No training, GPU allocation, or additional regression was run for this verification.
