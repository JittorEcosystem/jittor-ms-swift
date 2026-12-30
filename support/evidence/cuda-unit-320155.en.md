# Liger training on two GPUs and generation on one GPU

`tests/train/test_liger.py::test_sft` · MS-Swift `ff512877` · Qwen2.5-7B-Instruct · Liger Kernel 0.6.5

[Official runs and state reload](a-liger-sft-20261218.en.md) cover 251037.0, 276787.0 and 278355.0. We reuse the two-GPU pytest functional results. The test uses the final adapter for inference and has no distributed resume or performance requirement. This adds CUDA L2 for the repaired configuration. Speedup was not measured.

In 320043.0 the local BF16 attention path covered widths through 69. Step 320155.0 used one RTX 4090 on cscg-qh04, physical GPU 3, for 623 seconds. After extending the same kernel dispatch through width 70, we rebuilt the KV cache from the prefix that both backends had generated independently and checked only the last row. Each width from 31 through 70 had 28 calls with zero backend fallbacks. All 152,064 final scores matched the native last row of 320043.0 exactly. The first 39 rows came from free generation and the last from prefix replay. The original last-row discrepancy is documented below.

## Matched training versions and independent generation

We reused the two-GPU training run 276787.0 and its step-25 adapter. Step 319962.0 used Transformers 4.48.3 with different optimizer and cross-device token averaging defaults. Its first loss differed by 0.188869 and remains separate. Step 319996.0 collected the missing native training trace with Transformers 4.56.2 under the official training settings on two RTX 4090s at cscg-qh10 in 82 seconds. Neither collection repeated the full pytest.

Loss, gradient norm and learning rate at six logged steps and the final evaluation metrics met the absolute tolerance of 0.01 plus 1% of the native magnitude. The maximum absolute difference across 392 adapter tensors was below 0.001727. All 196 LoRA B matrices contained nonzero values. At step 25 the two AdamW moments each had 20,185,088 values in parameter group and slot order. Their maximum absolute differences were below 0.003268 and 0.000273 respectively. Both moments and the adapter had zero outliers and identical zero masks. Slot order alone does not verify parameter names or full training resume.

Step 320043.0 used one RTX 4090 at cscg-qh09 for 920 seconds. Each backend independently loaded the same candidate adapter and generated from 31 input tokens with seed 42, temperature 0.7, top_k 20, top_p 0.8 and repetition penalty 1.05. All 40 tokens and the decoded response matched with zero candidate fallbacks. The first 39 score vectors matched exactly. The final vector had 64,260 outliers and a maximum absolute difference of 0.1484375. This comparison used a shared adapter and does not establish generation parity between separately trained adapters.

| Step | Metric | Native | Jittor |
|---|---|---|---|
| 1 | loss | 3.149421453475952 | 3.1492104530334473 |
| 1 | grad_norm | 7.896949768066406 | 7.92087459564209 |
| 1 | learning_rate | 9.96057350657239e-05 | 9.96057350657239e-05 |
| 5 | loss | 2.32586407661438 | 2.320374011993408 |
| 5 | grad_norm | 3.697608709335327 | 3.6933510303497314 |
| 5 | learning_rate | 9.045084971874738e-05 | 9.045084971874738e-05 |
| 10 | loss | 1.2210260391235352 | 1.2208866119384765 |
| 10 | grad_norm | 2.622663974761963 | 2.5928726196289062 |
| 10 | learning_rate | 6.545084971874738e-05 | 6.545084971874738e-05 |
| 15 | loss | 1.0430370330810548 | 1.04394474029541 |
| 15 | grad_norm | 2.2167775630950928 | 2.2270686626434326 |
| 15 | learning_rate | 3.4549150281252636e-05 | 3.4549150281252636e-05 |
| 20 | loss | 0.9569839477539063 | 0.9566914558410644 |
| 20 | grad_norm | 1.7283329963684082 | 1.7352994680404663 |
| 20 | learning_rate | 9.549150281252633e-06 | 9.549150281252633e-06 |
| 25 | loss | 1.0065099716186523 | 1.0044361114501954 |
| 25 | grad_norm | 2.3386013507843018 | 2.337956428527832 |
| 25 | learning_rate | 0.0 | 0.0 |
| 25 | eval_loss | 0.9830827116966248 | 0.9757652282714844 |
| 25 | eval_token_acc | 0.7 | 0.7 |

SHA-256

- 319996.0 adapter_model.safetensors `a28e7c0f092b84a551595c050c920c29980bea0e11fb9ce2635479b0ad36ea95`
- 319996.0 trainer_state.json `adcc704c52fdbfdf0ac795edafe304a4adc28d7463ebe195bcb45127a8f5a6ce`
- 319996.0 optimizer.pt `dc30248ab7c591e44d0a74fedf5b0861273029c115b2bf93b9f225a8d4fc6474`
- 319996.0 optimizer.pt `dc30248ab7c591e44d0a74fedf5b0861273029c115b2bf93b9f225a8d4fc6474`
- checkpoint-25 optimizer.pt `85e4280e511c770b1ffa2683d04d339a298ae7e4f3bc4a1ab37d8cf53c8023c8`
- native 320043.0 JSON `af09d11bb129032e998c1847db8dfd71444922bbca40dc29a35cd1cacfa395b0`
- candidate 320043.0 JSON `db7d79c23288e8fde141676a87cd803995164bc869fa095a6f338e40a590aecb`
- 320155.0 prefix SHA-256 `b0ad57c3ce2f7f38aeffe9fdb57167805fe3b148e72d82dd0a12bb8cf82a3674`
- 320155.0 last.npy SHA-256 `2b40e79a2db24a28221f08005fa8ee8baf16c711cf03cd676f7a67c84d4157f2`
- 320155.0 route.py SHA-256 `2a3855de6a8ccdc490c620394846bc22fc60f6566b7a7843b825621d7661eb7a`
