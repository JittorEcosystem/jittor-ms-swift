# Ordinary NEFT: complete CUDA operand parity

The unchanged official test_neft passes on CUDA with the original pretrained Bert model, precision, embedding input, NEFT hook, save/reload and assertions. The base asset state is exactly matched. Genuine native noise is captured at the original hook and replayed after preserving its original uniform call; no arbitrary shared seed is substituted.

All800 complete actual-dtype operand pairs from2 original allclose and398 isclose calls pass independent validation. State isclose operands have identical value-byte hashes; raw allclose operands pass the predeclared rtol1e-5/atol1e-8. Candidate fallback is zero. No gradient/optimizer trajectory or performance assertion exists in this original.

Existing CUDA L1 is reused without double counting; L2 increases by one. C now has27 CUDA plus64 CPU,91/101 unique accepted. Six applicable GPU numerical nodes and full runtime release remain open.

[Evidence / 证据](c-neft-plain-l2-cuda-20261209.json) · [Fixture](../../tools/unit_neft_cuda_l2/run_gpu_fixture.py) · [Comparison](../../tools/unit_neft_cuda_l2/compare.py)
