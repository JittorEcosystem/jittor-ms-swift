# PEFT full-state CUDA parity and model lookup

PEFT LoRA passes the unchanged original on CUDA. All274 original full-base and adapter state comparisons retain548 independent actual-dtype operands with identical byte hashes. Genuine native initialization is replayed before original deepcopy/serialization. Candidate fallback is zero. The position_ids dtype root cause is fixed in Torch arange inference while preserving original model, precision, algorithm and assertions.

The original find_sub_module test passes on CUDA:201 parameters,2 buffers and all12 query Linear modules are CUDA-resident. Only the model loading device entry changes. This is GPU residency/lookup protocol acceptance; numeric, gradient, training and performance requirements are N/A and no L2 is credited.

Actual source851c9577 also passes the231-test CUDA core and CPU targeted factory regression. Full runtime smoke remains open and the default runtime pin is unchanged. All101 formal IDs were re-audited:33 GPU-applicable,63 host logic,5 official skips. These two new accepted nodes bring C to26 CUDA plus64 CPU,90/101 unique accepted;7 GPU numerical nodes remain. Existing passes are reused. The complete GPU goal remains active.

[Evidence / 证据](c-peft-state-find-cuda-20261209.json) · [Lookup fixture](../../tools/unit_peft_state_find_cuda/lookup/run_gpu_fixture.py) · [PEFT comparison](../../tools/unit_peft_state_find_cuda/peft/compare.py)
