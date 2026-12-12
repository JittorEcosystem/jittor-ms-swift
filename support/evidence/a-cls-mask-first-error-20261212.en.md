# Group A classification-mask observer first error

[Machine record](a-cls-mask-first-error-20261212.json). Actual **257893.0, qh06, one RTX4090**, FAILED/1:0. Environment bootstrap passed. The first2x54x1536 BF16 no-grad case failed observer fidelity before any Native/Jittor model-numerical acceptance.

Baseline/observed/baseline outputs and final CPU RNG states are identical. CUDA RNG states differ. Independent SHA256 reconstruction using the original public snapshot encoding matches baseline offset165888 and observed offset497664(3x). Both actual mask-return events come from original Dropout.execute. Masks were not inferred from zero input/output, and no production dropout-math defect is attributed.

Source shows the second matching invocation of the same standalone top-level no-grad module attempts default automatic replay. Original LoRA dropout is nested; this probe context is not equivalent. Retained mask graphs may materialize random work from refused capture, requiring GPU verification. Task-onlyv3 gives each arm a fresh identical stateless Dropout, preserving default replay flags, originalp/shapes/dtype/RNG restore, and exact output/gradient/RNG equality. It additionally requires no replay creation. Production code and original tests are unchanged.

Normal retryJob257962 requests one GPU and is PENDING/Priority, with no actual Step/allocation yet. Historical failures remain, repair is unverified, and noL1/L2/L4 or complete-node credit is granted. Complete42,remaining66are unchanged.
