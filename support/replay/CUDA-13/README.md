# CUDA-13 AdaLoRA replay bundle

This self-contained bundle preserves the exact CUDA-13 pytest source, its training probe, the probe's Python helpers, and its task-local training protocol. It exists because the unified delivery checkout uses global Jittor pin `507742d6c03fcad9a8609d078811dc5c4f7eea00`, while the accepted CUDA-13 measurement requires `e94112cdadc1e73a797519d85ddbde066c2938f9`. The bundle carries its own protocol file pinned to e941; it does not change the unified checkout or its global pin.

## Source identities

- The original pytest is unchanged from downstream test commit `3d3ad9bb45208c5efeed47cfb456ff4a7a6bd7e4`, SHA-256 `32e9a0b9264f7f1b5b9d48d5a859c164247c6fb446489e3c53e9b673a397063d`.
- The installed framework identity expected by the task is Jittor and jittor-compat `e94112cdadc1e73a797519d85ddbde066c2938f9`.
- The execution probe and its helper files are identified by `SHA256SUMS` and match the seven `measurement_source_sha256` entries from job 157264. They are copied as an execution snapshot; they are not represented as files introduced by pytest commit 3d3ad9bb.
- Swift source is version 4.5.2, commit `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`.

## Replay command

The replay is opt-in and runs a new three-step training job. It was not invoked while preparing this bundle. Copy this directory intact to the remote task source area as `source-audit/CUDA-13/replay-bundle/`, then submit:

```bash
CUDA13_REPLAY=1 sbatch source-audit/CUDA-13/replay-bundle/replay-cuda13-adalora.sbatch
```

The runner requests one GPU for at most 50 minutes, verifies every bundled source hash, sets offline model/dataset modes, uses the existing model, dataset, initial state, Swift wheel and e941 environment, then runs:

```bash
python -m pytest -q -p no:cacheprovider tests/test_public_adalora_cuda.py
```

The task's JIT coordinator must create `tasks/CUDA-13/runs/.jit-permit-$SLURM_JOB_ID` before execution proceeds. The output is placed under a fresh `tasks/CUDA-13/test-acceptance/replay-$SLURM_JOB_ID/` directory. No model or dataset download is attempted.

## Accepted run 157264

The already completed run used the same test/probe sources and fixture: `COMPLETED 0:0`, one pytest passed, three public Swift AdaLoRA updates, finite losses, observed parameter updates, exact framework identity and fallback `0 → 0`. It ran on one RTX 4090 and took 16:16 including first JIT compilation. This note does not claim the optional replay above has been run.

Fixed fixture identities from the accepted job:

- Dataset SHA-256: `9d08dc91615e0b52ce12442cc2ea6771a1ed38b3881391ab60bd419bda92ee1d`.
- Native initial-state NPZ SHA-256: `65093a08c48a9603a0685fb4918d952c6761f4b7cf4c80abf3a4dba893e35d68`.
- Model: existing local Qwen2.5-1.5B-Instruct snapshot; model config SHA-256 `98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670`.
- Exact measurement command and installed package receipts: workspace artifact `artifacts/cuda-adaptation-board/evidence/CUDA-13/public-integration-157264/157264/seed0-jittor.json`.

The AdaLoRA rank allocation observed during these three steps is reported as an observation, not a general rank-range validation: step zero used PEFT's initial full-rank mask, with subsequent masks read from `AdaLoraConfig.rank_pattern` after optimizer zeroing and the step callback. This run does not test or tune rank ranges beyond the fixed `init_r=4`, `target_r=2` fixture.
