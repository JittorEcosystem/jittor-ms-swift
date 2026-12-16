# LoRA current-config Native first-update reference (2026-12-16)

Only the Native reference at the first optimizer/scheduler-update boundary is qualified for `tests/export/test_quant.py::test_lora_merge_export_minimal`. The candidate has not executed this stage. Existing L1 is unchanged: zero new complete official nodes, unique L1 or whole L2/L3/L4; default installation is not certified.

`269884.0` completed and archived on one RTX 4090. Original Qwen2-0.5B, 19 training samples, seed/data_seed42, BF16 base, 336 F32 adapters, GC route and max_steps=2 remain unchanged; execution stops only at original on_step_end global_step=1. The optimizer is adamw_torch_fused with genuine Native Torch CF301/_C819a, Transformers4.56.2, PEFT0.19.1 and Accelerate1.16.0.

Independent NumPy audit rereads sealed raw arrays. Plain-before/observer/plain-after endpoints match bitwise, including original identities and final RNG. All 336 parameters, complete Adam m/v/step states and 336 preclip/postclip gradients are verified. Actual loss is 0.9942354559898376 and clip norm 8.554240226745605. Replaying the original F32 clipping coefficient gives zero postclip bit differences. Actual first-step LR is 0.0001, changing to 0.00005 after scheduling. Saved GC=True and the original Swift-prepared Trainer field=False are separately verified.

First-dropout input/output match the prior sealed Native arrays bitwise. Historical 234614 uses adamw_torch instead of the current fused configuration and retains only its partial diagnostic scope. The new reference is sealed persistently without relying on old /tmp. Model assets and large arrays remain on the server.

Logits were not captured. Step two, complete training, merge, export and the complete official example remain unaccepted. The 88-second duration and sampled whole-card 1756MiB peak are scheduling evidence only, not L4. Independent audit SHA256: `43fd16f462c0516554a9cf63dce31a386aa9bfcdb4a34453b2983d54c2a395ae`; persistent gold-manifest SHA256: `9a5ab197ae77a85eaac366e8775849755dc93ae85b8c6c4b8ded8943203e9dd2`.

[JSON](./b-lora-native-firstupdate-reference-20261216.json) · [First-dropout prefix](./b-lora-firstdropout-prefix-accepted-20261216.en.md)
