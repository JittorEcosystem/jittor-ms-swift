# FP32 LoRA injection and ViT ResTuning CUDA L2

Pinned Swift ff512877 and tested public Jittor source 851c9577. Independent native PyTorch and Jittor each execute the unchanged official assertions on one RTX 4090, retaining full models, dtype, algorithm, inputs, persistence and both ResTuning variants. Both use highest FP32 matmul precision with matmul/cuDNN TF32 disabled. The separately reviewed independent L2 contract uses PyTorch 2.11 FP32 defaults: rtol=1.3e-6, atol=1e-5.

- `tests/tuners/test_swift_base.py::TestSwift::test_swift_lora_injection`: all146 original logits/LoRA-state operand pairs pass; maximum absolute difference9.5367431640625e-6. Only genuine native initialization of72 trainable tensors is replayed.
- `tests/tuners/test_swift_restuning.py::TestSwiftResTuning::test_swift_restuning_vit`: all4 original logits/state-sum operand pairs from both variants pass. Logits maximum absolute difference1.6689300537109375e-6; state sums1.52587890625e-5, within the combined relative/absolute tolerance. Full base-state hashes and allthree original ones(1,3,224,224) inputs match exactly. Only96 newly initialized parameters per variant are replayed.

Actual comparison operands reside on CUDA; candidate fallback is zero. Existing L1 is reused without double counting; two L2 nodes are added. No gradient, optimizer or performance claim. Group C now has32 GPU and63 host nodes accepted:95/101 unique,5 official skips and1 GPU node still open.

The new BF16 LoRA injection candidate run fails the unchanged official allclose atline172 between pre-save and reloaded logits. It remains unaccepted; the extra cross-framework dtype tolerance cannot override that assertion. Earlier default-precision and uniform-tolerance failures remain retained. No claim is made for the current default runtime pin, the whole runtime, other models or dtypes.

[Metrics](c-approved-precision-l2-cuda-20261209.json) · [LoRA fixture](../../tools/unit_precision_cuda_l2/injection/run_gpu_fixture.py) · [LoRA comparison](../../tools/unit_precision_cuda_l2/injection/compare.py) · [ViT fixture](../../tools/unit_precision_cuda_l2/vit/run_gpu_fixture.py) · [ViT comparison](../../tools/unit_precision_cuda_l2/vit/compare.py) · [PyTorch 2.11 tolerance reference](https://docs.pytorch.org/docs/2.11/testing.html#torch.testing.assert_close)
