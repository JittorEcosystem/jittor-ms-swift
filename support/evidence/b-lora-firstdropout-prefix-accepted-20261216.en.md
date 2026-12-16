# LoRA first-dropout model-prefix acceptance (2026-12-16)

The existing L1 for `tests/export/test_quant.py::test_lora_merge_export_minimal` is unchanged. Acceptance covers only the first q_proj LoRA dropout forward-return prefix: zero new complete official nodes, unique L1 or whole L2/L3/L4.

`269539.0` completed on one RTX 4090. Candidate plain-before/observer/plain-after controls and the three reused Native controls from `268875.0` pass. Seven raw arrays match bitwise, including FP32 CUDA dropout input and output, each `[1,140,896]` with 125,440 elements. Original resolved configuration, Trainer arguments, model assets and dependency identities match; all four archives pass integrity checks.

Original gradient_checkpointing=True is retained: SwiftMixin enables model checkpointing/input gradients, then resets the Trainer field to False to avoid duplicate enablement. The model path was not manually disabled. Execution stops at the first dropout return: training_step_calls=1, dropout_calls=1, global_step=0 and optimizer_updates=0. Subsequent training, merge and export were not executed.

The evidence was collected from experimental tree `d95ca7246cd7a9784859b3102c2640ae49446882`. The corresponding bounded core repair was subsequently published at `ece4bfbc079a8f5e2b2c6b0b827ae1625b115234` ([PR19](https://github.com/King-Wood-Shen/jittor/pull/19)); default installation remains uncertified. The old `268875.0` failure with 43,467 output bit differences remains unchanged. The server-original independent audit SHA256 is `e1b97ba32f04e210116edf0b8e227266dd82453094311e7da134d3098d28bee4`.

[JSON](./b-lora-firstdropout-prefix-accepted-20261216.json) · [Previous diagnostic](./b-lora-firstbatch-firstdropout-diagnostic-20261216.en.md)
