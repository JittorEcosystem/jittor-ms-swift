# F group Qwen3-ASR original audio test

Pinned upstream `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`, official node `tests/test_align/test_template/test_audio.py::test_qwen3_asr`. The original 128-token audio generation and assertion `response == 'language Chinese<asr_text>甚至出现交易几乎停滞的情况。'` were unchanged. The original audio SHA256 is `46dbc998c9d1d48111267c40741dd3200f2e5bcf4075f8c4c97f4451160dce50`.

| Stage | Original result | Actual resources | Scope |
|---|---|---|---|
| Independent PyTorch native L1 | Numeric Step `255087.0`, Slurm COMPLETED, JUnit 1 passed | `cscg-qh13`, one RTX 4090, physical GPU7, peak allocated 4,698,449,408 B | Separate native reference; no Jittor credit |
| Jittor L2 | Numeric Step `255134.0`, Slurm COMPLETED, JUnit 1 passed | `cscg-qh13`, one RTX 4090, physical GPU7, peak allocated 4,129,480,704 B | Private compatibility fix for boolean audio padding; unchanged assertion |

The test source SHA256 is `7810f0e32c18374c035e71a372f7452434a67e7c730af072a56cedd637067f21`. The Jittor runtime `nn/rnn.py` SHA256 is `65892fe0d0301f07019e636dfb0bdfc90e086ea80b67ac7014bdd559d8ab2f14`. Complete JUnit, device receipt and logs remain in the F worker. Earlier failed jobs are retained without pass credit. The original test has no training or performance assertion, so L3 and L4 do not apply. This record covers only the pinned source, audio, model assets and private runtime; it does not certify a default installation or other ASR cases.

[中文](f-qwen3asr-audio-original-cuda-20261213.md)
