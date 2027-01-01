# Qwen2-VL-7B-Instruct LoRA aligner training

[Official case](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_freeze.py#L67) · [Per-microbatch results and digests](aligner-326553.json) · [Earlier L1 record and discrepancies](cuda-unit-314575.en.md)

Native PyTorch 2.11.0+cu130 step 326472.0 and Jittor 2.0.2 step 326553.0 each ran the pinned test function on one RTX 4090 with Transformers 5.13.0 and Qwen/Qwen2-VL-7B-Instruct (ddf2be4). The device guard retained the Slurm allocation. The requested two-GPU topology remains unverified. The earlier functional record supplies L1. These comparisons add no pytest counts. Jittor recorded zero backend fallbacks.

Each run sampled 20 rows from COCO 2014 validation and 20 from English Alpaca GPT-4, with 38 training and two validation examples. Both trained for one epoch with batch size two, four accumulation microbatches and seed 42. Only the four merger LoRA weights were trainable. Jittor used the native sample order, initial LoRA weights and buffers. Step 326472.1 exposed dtype differences in 131 frozen vision parameters. The repaired run checked that conversion back to BF16 preserved the values, then matched shapes, dtypes and value digests for 734 parameter tensors and three buffers. This result excludes the uncorrected default loader and full fine-tuning.

All 19 training and two evaluation input digests matched, including applicable image tensors, positions, labels and masks. The predeclared tolerance was 0.01 + 0.01 × abs(native). Checks covered each microbatch loss, gradients and pre-update values of all 151,552 trainable elements, and final weights. There were no missing gradients, nonfinite values, zero-mask differences or tolerance violations. Maximum absolute differences were 0.004038 for loss, 0.002264 for gradients and 0.000546 for final parameters.

| Metric | Native | Jittor |
|---|---:|---:|
| Mean training loss | 1.296992 | 1.295764 |
| Evaluation loss | 1.507338 | 1.502232 |
| Evaluation token accuracy | 57.6923% | 57.6923% |
| Highest device usage sampled every two seconds (MiB) | 18,874 | 20,720 |

Both completed five updates and changed 151,552 elements relative to initialization. The fifth gradient norm was zero on both sides. AdamW still applied momentum and weight decay. Reconstructing each update from the retained accumulated gradients matched measured parameters within 1.1 × 10⁻⁹. The derived_adamw entries are offline estimates. Both sides verified the saved adapter and read back the step count at checkpoint 5. The case requires neither resume nor performance testing. No resume or speed claim is made.
