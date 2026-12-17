# Embedding Native Flash prerequisites; no official acceptance

This evidence covers prerequisites for `tests/train/test_embedding.py::test_embedding` only. The community wheel matches its published SHA256 and 242,514,064-byte length. All105 RECORD entries verify;85 packaged Python files byte-match pinned upstream2.8.3. Reproducible source attestation for the CUDA binary is not claimed.

The ELF requires at most GLIBC2.32 and satisfies this host GLIBC2.34 and C++ version symbols. An independent genuine Torch2.11.0+cu130/Transformers4.56.2 process imports FlashAttention2.8.3 and loads the expected CUDA13 libraries and candidate extension, without Jittor or CUDA initialization. Exact original pytest collection passes. Preliminary CLI help only exercised the tuner parser; a separate public SFT pipeline import and complete help check passes. All13 model files and original dataset files were fully rehashed. Exact model-literal routing and all5749 raw STSB rows verify; no reduced corpus is substituted.

Confirmed single4090 Job267216 is PENDING/Priority at this snapshot; no numeric Step or actual allocation exists yet. Its same-allocation plan is UUID plus BF16 dense/packed forward/backward preflight, then the unchanged original batch4/accumulation4,1745training/17validation rows,437microsteps,110updates and22save/evaluation events. Every adapter, optimizer, scheduler and RNG checkpoint is read back on private node scratch. Necessary receipts persist; permanent raw scratch retention is not claimed. Independent terminal audit must still verify Slurm,JUnit,all receipts,optimizer counters and finite training logs.

**Only dependency and offline-entry prerequisites pass. The original GPU test has not run; no L1/L2/L3/L4 or whole-node acceptance is added.** A remains43complete/65remaining. Large assets stay on the server; Mac retains small receipts only. The previous slow download fragment is preserved.

See the[complete machine-readable evidence](a-embedding-native-flash-readiness-20261215.json).
