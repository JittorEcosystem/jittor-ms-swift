# ModernBERT original Jittor L1/L3 acceptance

The original `tests/train/test_cls.py::test_bert` passed on Step 269473.0 on one RTX 4090 at qh04, with zero skips. Native original evidence from 263929.0 is reused.

Jittor completed 990 microsteps and 248 Trainer updates with SDPA, FP32 parameters and FP16 AMP. There were 244.0 Adam updates and 4.0 AMP skips. All five checkpoints were read back, and the final checkpoint executed all 20 original inference samples on CUDA. The framework fallback count was zero.

The run used CUDA source 9896a644 plus the bundled FlashAttention publication patch. With `JITTOR_TORCH_DISABLE_FLASH_ATTN=1`, the runtime omits the bundled FlashAttention package and distribution metadata. ModernBERT selects SDPA through its original configuration. Deployment tests cover the default behavior.

Original L1/L3 pass. L2 and applicable L4 remain open. See the [evidence](a-modernbert-original-269473-20261216.json) and [configuration patch](a-modernbert-original-269473-20261216.patch).
