# LoRA training-entry and first-dropout diagnostic (2026-12-16)

Retain the existing L1 for `tests/export/test_quant.py::test_lora_merge_export_minimal`. This adds no complete official node, unique L1, L2/L3/L4 or default-install credit.

`268833.0` (one RTX 4090) validates only the original training-step entry prefix: five actual input tensors are bitwise equal and the CPU seed42/n19 sampler permutation matches. Forward, dropout and optimizer update were not executed; this is not a training pass.

The first dropout in `268875.0` (one RTX 4090) fails numerically. Actual FP32 CUDA input `[1,140,896]` is bitwise equal to Native. The 43,467 output bit differences decompose into 11,929 keep/drop differences and 31,538 scaling differences where both sides keep a value. Native counters advance 0→4 versus candidate 0→125440. Raw RNG-state bytes across codecs were not compared. CPU reconstruction of the Native Philox recipe has zero mask/output differences; it explains that recipe, not a candidate repair or pass. The actual grad/no_grad Python branch was not directly captured.

This failed stage remains explicit; any generic repair and rerun require separate acceptance. Input equality does not establish dropout, training or merge/export acceptance. See [structured evidence](../support/evidence/b-lora-firstbatch-firstdropout-diagnostic-20261216.json) and [existing L1](../support/evidence/b-lora-merge-unobserved-state-20261211.en.md).
