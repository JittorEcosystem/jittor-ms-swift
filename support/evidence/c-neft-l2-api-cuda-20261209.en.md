# NEFT-LoRA CUDA numerical parity and bounded negative API scope

[中文](c-neft-l2-api-cuda-20261209.md) · [English](c-neft-l2-api-cuda-20261209.en.md)

NEFT-LoRA passes its unchanged ff512877 original at native Step251366.0 and candidate Step251368.3, each on one RTX4090. All154 independent original operand pairs pass: ten complete embedding operands at rtol=1e-5/atol=1e-8 and144 complete state operands with bitwise value hashes. Maximum embedding difference is 0. Both sides use exact pinned base assets, two genuine native-generated NEFT noise tensors and72 native LoRA initialization tensors. Shapes, precision, noise bounds, algorithms and original positive/negative assertions remain intact. Candidate source is c78fb259437ad0a6d1dcef35aa9b701aa3c60271 and fallback remains zero.

The existing configured GPU originals for save_to_peft_mix and save_to_peft_param are reused, native Steps247100.2/.3 and candidate Steps247110.3/.4, one RTX4090 per Step, actual candidate source1da1b1c5e1b572493fd71e52b61f7ff863c2e98a. Numerical, gradient, training-trajectory and performance stages are inapplicable to those two API-only originals. Their broad exception handlers can catch their own failing assertion: the evidence proves only original control-flow completion and GPU model preparation; it does not independently prove conversion rejection or an exact exception message.

One new total accepted node and two CPU-to-GPU transfers raise C to23 CUDA and65 CPU accepted nodes,88/101 overall. The transfers do not add total accepted nodes. Existing CUDA L1 evidence is moved into the category without double counting; numerical L2 increases by one. The complete GPU goal and runtime release remain open. No gradient, optimizer trajectory or performance claim is added.

`tests/tuners/test_neft.py::TestNEFT::test_neft_lora`  
`tests/tuners/test_swift_base.py::TestSwift::test_save_to_peft_mix`  
`tests/tuners/test_swift_base.py::TestSwift::test_save_to_peft_param`  

[Evidence / 证据](c-neft-l2-api-cuda-20261209.json) · [Fixture](../../tools/unit_neft_cuda_l2/run_gpu_fixture.py) · [Comparison](../../tools/unit_neft_cuda_l2/compare.py).
