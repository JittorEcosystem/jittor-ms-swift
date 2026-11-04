# BoNE fine-tuning

`bone_acceptance.py` calls the fixed ms-swift public `SwiftSft` flow and selects
`BoneConfig` with `tuner_type='bone'`. Run its `train` and `reload` actions as
separate processes on the approved CUDA node, using the existing Qwen2-0.5B
Base, four-row JSONL and FP32:

1. Verify that `requires_grad` contains only PEFT `bone_block` parameters,
   record every BoNE gradient at each step, require every permitted parameter to
   change on all three optimizer steps, and require frozen parameters to remain
   bitwise unchanged.
2. Save `checkpoint-3` through Swift Trainer, then reload it in a fresh process
   with `get_model_processor` and `Swift.from_pretrained`. Compare every loaded
   tensor hash with the final pre-save value.

Keep the model, data, cache, training output and result outside the repository.
This is one bounded CUDA representative configuration; it does not cover other
models, target modules, dtypes or initialization variants.
