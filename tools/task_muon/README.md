# CUDA-30 Muon / MuonClip

This task-local harness keeps the accepted 0.5B Qwen2 model and four-row JSONL read-only. It runs each optimizer independently with a native Torch fixed-gradient oracle, a Jittor CUDA candidate fixed-gradient oracle, and three public `swift sft` steps with `tuner_type=full`.

For MuonClip, the fixed-gradient case compares the public `MuonClip.step(max_logits=...)` update with clipping enabled and disabled, and checks the exact `sqrt(tau / max_logits)` scaling. The full SFT run uses `qk_clip_tau=1.0`; a line trace of the locked Swift implementation records only execution of the QK clipping branch. It does not change optimizer code or its mathematical result.

The shared repository has `compatibility.json` pinned to the approved Jittor commit while `support/training-protocol.json` still names an older commit. This task keeps the global protocol untouched; its runner validates both installed Jittor distributions against the task's locked `compatibility.json` SHA.

All training outputs, checkpoint weights and JIT cache stay under the external CUDA-30 state root. Run only on a Slurm CUDA node with user-scoped resource and JIT reservations.
