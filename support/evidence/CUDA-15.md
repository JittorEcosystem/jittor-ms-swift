# CUDA-15 DoRA evidence index

This index binds the original failure and bounded deterministic pass to the external evidence archive. Hashes are SHA-256. The original `lora_dropout=0.05` run remains failed; the separate `lora_dropout=0.0` run passed its frozen 50-artifact score. This does not claim task-wide CUDA support.

| Evidence | SHA-256 | Archive path |
|---|---|---|
| Original 8-step default-dropout report; parity failed | `fee1d1caf909978a58ceefc036b3e5f861403aff4c1367752150b22d6ab4b27c` | `/Users/xinshen/Desktop/master2/清华/jittor/artifacts/cuda-adaptation-board/evidence/CUDA-15-final-report.md` |
| Dropout RNG root cause and bounded acceptance | `439f926f71bbb2ce64608b17d9b5afdfa2ec5fe915b8e4b7bb2c66c0e2a4ede2` | `/Users/xinshen/Desktop/master2/清华/jittor/artifacts/cuda-adaptation-board/evidence/CUDA-15-root-cause-report.md` |
| Frozen deterministic acceptance protocol | `61085d065998b830eacf1cf56a4e014cb3c93011ab18cd3454f9eb314c83790d` | `/Users/xinshen/Desktop/master2/清华/jittor/artifacts/cuda-adaptation-board/evidence/CUDA-15-nodropout-eight-step-protocol.md` |
| Maintained structural comparison output | `c882e080dbbeedf31e8f2a1ae93c279458bf08185254c52bb77df220c9aa3817` | `/Users/xinshen/Desktop/master2/清华/jittor/artifacts/cuda-adaptation-board/evidence/CUDA-15-cuda-nodropout-eight-v1/comparison.txt` |
| Frozen numerical scoring: 50 artifacts, 0 failed fields | `86806e6a579bd7986fb66ce28a5b63e4e1ead1ec9ac9d37c9ceaf8c17611ea0f` | `/Users/xinshen/Desktop/master2/清华/jittor/artifacts/cuda-adaptation-board/evidence/CUDA-15-cuda-nodropout-eight-v1/threshold-score.txt` |
| Original arrays and run artifacts bundle | `3e4e442518dae4e801e1179b7fda1810242f4eb8bbb4c3f33a6b25f3feafd7ff` | `/Users/xinshen/Desktop/master2/清华/jittor/artifacts/cuda-adaptation-board/evidence/CUDA-15-cuda-nodropout-eight-v1/evidence-bundle.tar.gz` |
| Python 3.11.18 host suite: 173 passed | `fb346017242dea77113fe409a0d2f6a4465a6ae56938c9d0f19867e5cfa0d7bd` | `/Users/xinshen/Desktop/master2/清华/jittor/artifacts/cuda-adaptation-board/evidence/CUDA-15-host311-validation.log` |
