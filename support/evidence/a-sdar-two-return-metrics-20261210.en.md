# Group A: complete returns for two original SDAR tests

The two pinned MS-Swift `ff512877` originals below now have complete returned-metric L2 evidence. Retained CUDA L1 and tensor comparisons are reused. Production math, upstream tests, input shapes, beta and tolerances are unchanged.

| Original | Original configuration and supplemented returns |
|---|---|
| `tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss` | 4×6, float32, original mask, teacher=student, beta=5; one actual loss and four actual returned metrics |
| `tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate` | 2×3, float32, original all-one mask, student=0, teacher=0.5, beta=1/10; two actual losses and eight actual returned metrics |

The completed independent Native capture comes from `253361.0`: both original pytests finish, totaling two passes with pytest exit 0, and all three function-call results are saved. That job subsequently fails an unrelated startup preflight and is ended with TERM: root FAILED 143:0 and Step CANCELLED 0:15. Only its completed mathematical reference is reused; the whole job is not relabeled as passed. Retained original L1 `190689.26` / `190689.27` remains intact.

Final Jittor `253395.0` is COMPLETED 0:0 on one RTX 4090, with root exit 0:0. The original pytest has two passes, no failure, skip or xfail. The Torch namespace belongs to Jittor and CUDA is enabled. Inputs and losses are verified as float32 / `cuda:0`, and before/after fallback counts are zero. Native uses Torch 2.11.0+cu130; candidate uses Jittor 2.0.2 at source commit `20a684b22332f1909e89b0ac3b0a485d46274238` (core baseline `14ddb23eb445ad1a2b6192ecd3e5276df7beee78`). Each run uses one GPU of the same model; no cross-device performance acceptance is granted.

The unchanged retained frozen-input bridge is reused, and actual student/teacher/mask operands are compared against retained Native artifacts. Three losses and twelve metrics satisfy the prefrozen `abs(candidate-reference) <= 1e-5 + 1e-5*abs(reference)` bound; measured maximum absolute difference is **0**. Shape, dtype, device, masks, zero structure and gate active ratio also match. Metrics cover `sdar/gate_mean`, `sdar/gate_active_ratio`, `sdar/teacher_gap_mean` and `sdar/loss`. Original zero-loss / gate=0.5 and higher-beta monotonicity assertions pass.

Startup failures remain recorded: `253361.0` inherits Native startup paths during cache preflight and imports the installed old package; verification is changed to a no-site standard-library process. In `253368.0`, runtime generation overwrites the input bridge appended to sitecustomize; input-device guards fail (two failures, no captured returns). The same bridge is activated at pytest call after runtime bootstrap, with bridge-state and CUDA-input guards before the function executes. Neither failure contributes acceptance. The final observer reads operands/returns and returns the original function result unchanged.

Neither original requests backward or has a model, optimizer, checkpoint or performance assertion. L3/L4 are source-inapplicable; no gradient or performance support is added. Only two complete CUDA node records are added. Their existing L1/tensor-L2 aggregate coverage is not counted again. Default dependency pins differ from the recorded source; default installation and the complete inventory remain uncertified. See [public fields](a-sdar-two-return-metrics-20261210.json). Raw input arrays, logs, device UUIDs, JUnit and verification artifacts remain outside the repository.
