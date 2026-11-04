# CUDA-26: SFT generation-based evaluation

[简体中文](CUDA-26.md)

This record covers one CUDA configuration for `examples/train/predict_with_generate`. After one LoRA SFT update of Qwen2-0.5B Base, `predict_with_generate` ran on the single held-out conversation with up to eight new tokens. The run records Swift's ROUGE/BLEU metrics and the raw token sequence returned by `model.generate`.

Held-out sample `5b11ea2384e142c0` has reference “你好。” and generated text “Hello is a greeting that is used to”; both ROUGE-L and BLEU-4 are 0. Prediction, reference, and sample ID are uniquely associated through the actual eval JSONL. Raw generation token IDs are kept distinct from tokens re-encoded for text metrics. Full evidence is at remote `tasks/CUDA-26/runs/base-chat-generate-153785/`.

This result validates only the single-example generation and metric path for the configuration above; it does not establish generation quality or other model, data, or length configurations. Slurm marked the job FAILED because the final validator assumed the wrong Swift output path; the training and prediction artifacts passed after correcting the path and sample association.
