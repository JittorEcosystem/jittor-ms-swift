# Part: independent CUDA weight and switching parity

[中文](c-part-l2-cuda-20261209.md) · [English](c-part-l2-cuda-20261209.en.md)

The exact ff512877 original passes all phases on native Step250347.0 and candidate Step250511.3, each using one RTX4090. All11 original isclose comparisons retain both actual operands: the768x768 Part weight and ten pairs of logits. All22 independent CUDA float32 operand pairs pass rtol=1e-5,atol=1e-8; maximum absolute difference is 4.76837158203125e-07. The same pinned StructBERT asset revision561c9b4cb4926a6f65d9d50c27ae4d8da7e31912 supplies the base. The first query Part weight is explicitly set to ones by the original. No random added adapter contributes to the asserted forward values: the original activates its later LoRA only after all numerical forward assertions.

Original state-string equality, trainable flags, positive/negative comparisons, saved weights, meta/CPU offload and adapter activation checks remain intact. Asserted operand residency is CUDA; inactive parameters retain the original CPU/meta lifecycle. Candidate fallback stays zero. Actual source is c78fb259437ad0a6d1dcef35aa9b701aa3c60271, distinct from the recipe-declared2656f4954c50a72e751c86ab014083036d97bcd0.

Existing L1 is reused and one L2 is added. The original has no loss/backward/gradient assertion, optimizer trajectory or performance requirement. Runtime PR3 remains Draft, default-pin acceptance and the full C goal remain open.

`tests/tuners/test_swift_base.py::TestSwift::test_part`

[Evidence / 证据](c-part-l2-cuda-20261209.json) · [Fixture](../../tools/unit_part_cuda_l2/run_gpu_fixture.py) · [Comparison](../../tools/unit_part_cuda_l2/compare.py).
