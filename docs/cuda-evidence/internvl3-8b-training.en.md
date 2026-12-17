# InternVL3-8B CUDA training and reload

The [official train.sh](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/internvl3/train.sh) uses OpenGVLab/InternVL3-8B and AI-ModelScope/LaTeX_OCR:human_handwrite#20000. The run used 19,987 training rows, 13 validation rows, BF16 LoRA with rank 8 and alpha 32, an effective batch size of 16, and a maximum length of 4096.

Training used two RTX 4090 GPUs, ZeRO-3 with CPU parameter and optimizer offload, and compatibility-layer AdamW. Runtime adaptations covered shard loading, gradient recomputation, image-token indexing, and stochastic depth. Step 246001.1 ended after shared storage filled. Step 251513.0 resumed from the audited checkpoint-700 and completed 1,249 updates and 25 evaluations. Final validation loss was 0.00009005364.

All 196 LoRA B matrices in the final adapter showed updates. A fresh single-GPU process reloaded checkpoint-1249, generated the reference LaTeX on one original validation image, and passed the zero-backend-fallback assertion. [Machine-readable acceptance record](internvl3-8b-training.json)

Training and the independent reload both passed. The job later timed out waiting for export, and the compute node temporary directory was subsequently unavailable. The final checkpoint archive could not be exported. The acceptance record retains the reload result and file SHA-256 digests.
