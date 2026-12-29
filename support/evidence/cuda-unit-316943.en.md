# CUDA regression training and inference · Qwen/Qwen2-VL-2B-Instruct

`tests/train/test_multilabel.py::test_reg_mllm` · MS-Swift `ff512877` · Transformers 4.56.2 · `sentence-transformers/stsb:reg#200`

[Original pytest runs](e-reg-mllm-20261217.en.md) established L1. Those historical runs ended at different step counts. The paired comparison below uses a separate 25-update reference. All CUDA steps used one RTX 4090 each.

**Training (L2 and L3).** PyTorch 290678.0 and Jittor 316731.0 (qh06) agreed on all 99 microbatch losses and 25 update records. The candidate initialized 393 trainable tensors with seed 42 and verified their hashes. The saved gradients matched at microbatches 2, 3, 4, 8, 12, 40, 80, 96, 99. Parameters and both Adam moments matched at updates 1, 2, 3, 10, 20, 24, 25. No backend fallback was recorded.

**Inference (L2).** The training invocation failed at inference because the observer accepted the wrong keyword. Its failed pytest result is retained. The saved adapter was reconstructed from the matching step-25 parameter archive and verified against the original candidate file hash. The additional configuration matched. The files `args.json` and `adapter_config.json` came from 274039.0 and differ in file hash. Checks covered task, label count, precision, dataset, split, LoRA rank and scale.

The native inference reference used the FP32 parameter archive. The restored candidate retained its BF16 score head. Their decoded adapter tensors were equal after conversion to FP32.

Step 316943.0 on cscg-qh04 (00:10:50) ran the original final inference call with that adapter. The inputs, first recorded projection input, both regression scores and both response/label digests matched PyTorch 314808.0 with no fallback. This comparison adds no pytest pass. The example does not resume optimization or require a performance measurement. L4 does not apply. Peak memory was not measured.

## SHA-256

- 290678.0 · `1e36fb649fb207c52b4d66eb57d544e9878720173c57df24980aa63871beb53a`
- 316731.0 · `d26ba9603f6079c161402de9040cb33e02a501013641cef2953aede04b1e8ead`
- adapter_model.safetensors · `92795246ff5b84d070c252f682b53bad16123cf5b0f05f485a5592fa8d9c8678`
- 316943.0 · `a566ba85f9268285b9c83af209b957afc2c2a4e4f15655262bcb0fed5290e0d4`
- manifest · `786113d946207df45db53546a12837c9bc44605b6aa458359c047fb0d3a16c41`
