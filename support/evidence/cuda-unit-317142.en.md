# CUDA regression training and inference · Qwen/Qwen2.5-1.5B-Instruct

`tests/train/test_multilabel.py::test_reg_llm` · MS-Swift `ff512877` · Transformers 4.56.2 · `sentence-transformers/stsb:reg#200`

[Original pytest runs](e-reg-llm-20261217.en.md) established L1. Those historical runs ended at different step counts. The paired comparison below uses a separate 25-update reference. All CUDA steps used one RTX 4090 each.

**Training (L2 and L3).** PyTorch 290815.0 and Jittor 316729.0 (qh04) agreed on all 99 microbatch losses and 25 update records. The candidate initialized 393 trainable tensors with seed 42 and verified their hashes. The saved gradients matched at microbatches 8, 12, 40, 96, 99. Parameters and both Adam moments matched at updates 2, 3, 10, 24, 25. No backend fallback was recorded.

**Inference (L2).** The training invocation failed at inference because the observer accepted the wrong keyword. Its failed pytest result is retained. The saved adapter was reconstructed from the matching step-25 parameter archive and verified against the original candidate file hash. The additional configuration matched. The files `args.json` and `adapter_config.json` came from 274126.0 and differ in file hash. Checks covered task, label count, precision, dataset, split, LoRA rank and scale.

Step 317142.0 on cscg-qh04 (00:10:09) ran the original final inference call with that adapter. The inputs, output of the first scaled dot-product attention call, both regression scores and both response/label digests matched PyTorch 314630.0 with no fallback. This comparison adds no pytest pass. The example does not resume optimization or require a performance measurement. L4 does not apply. Peak memory was not measured.

The restored candidate retained a BF16 score head. All 393 adapter tensors matched the inference reference after conversion to FP32. Step 316939.0 failed before inference because a packed attention library depended on an old path. The retry used the same CUDA objects relinked with a relative library path.

## SHA-256

- 290815.0 · `8ac1c1677a26678b7cd711a95dd1d1e65ac297540d0753b2aa68fdf8a51f653b`
- 316729.0 · `22513694ff9698be52d54fc58b3ea6fd7db10041860908115672dadae67e887b`
- adapter_model.safetensors · `3f932ae614ee346069f06b935c12d75c507f41af424f8efe200c6ea006541221`
- 317142.0 · `e00b677808ba9a4d7ccf6534414193a55481ff60c036a8e2017eea6900c1640f`
- manifest · `571012cb55dd9babeddc78db1a347348d663611457b0b35804a9985f04736f36`
