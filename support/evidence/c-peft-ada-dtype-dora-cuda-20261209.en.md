# PEFT AdaLoRA / dtype and DoRA CUDA L2

Three unchanged official CUDA originals pass independent L2: AdaLoRA346 original state comparisons /692 bitwise-equal operands; PEFT dtype274 comparisons /548 bitwise-equal operands; DoRA conversion432 comparisons /864 passing operands. Candidate fallback is zero. Original complete models, dtype, algorithm, save/reload/conversion and assertions remain intact.

DoRA uses genuine native random first-base initialization before prepare and144 LoRA A/B tensors. Its72 derived magnitude vectors are computed independently and never replaced by native values. The original zero LoRA-B precondition is checked before replay. Of864 operands,576 random state operands are bitwise equal;288 derived magnitude operands pass the predeclared rtol1e-5/atol1e-8, maximum absolute difference5.960464477539063e-8. All original duplicate and override conversion branches remain exercised.

Existing CUDA L1 is reused. Three L2 acceptances are added; two new total nodes and one CPU-to-GPU transfer bring C to30 CUDA plus63 host logic,93/101 unique accepted. Five official skips are separate. FP32/BF16 LoRA injection and ViT numerical stages remain incomplete. These originals have no gradient/optimizer trajectory or performance assertions. The complete GPU goal and runtime smoke/release remain open.

[Evidence / 证据](c-peft-ada-dtype-dora-cuda-20261209.json) · [DoRA fixture](../../tools/unit_dora_cuda_l2/run_gpu_fixture.py) · [DoRA comparison](../../tools/unit_dora_cuda_l2/compare.py) · [PEFT comparison](../../tools/unit_peft_state_find_cuda/peft/compare.py)
