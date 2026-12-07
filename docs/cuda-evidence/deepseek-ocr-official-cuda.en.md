# DeepSeek-OCR CUDA validation

[简体中文](deepseek-ocr-official-cuda.md) · [Machine-readable receipt](deepseek-ocr-official-cuda.json)

The official example at Swift revision `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` uses `deepseek-ai/DeepSeek-OCR`. BF16 LoRA training ran on one RTX 4090 using the handwritten LaTeX OCR subset. Native PyTorch job `218016` and Jittor job `220343` each completed 1,249 updates and 25 evaluations. Final evaluation losses were 0.025065 and 0.020649 respectively. Jittor recorded zero backend fallbacks and its first-update loss passed the original 20% relative tolerance. [Official training script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_ocr/train.sh)

Single-GPU job `218033` validated streaming and non-streaming base-model inference. Visible text matched across backends, and raw streaming token sequences differed. The training receipt documents the final checkpoint save. The evidence covers training, evaluation and separate base-model inference. [Official inference entrypoint](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_ocr/infer.py)
