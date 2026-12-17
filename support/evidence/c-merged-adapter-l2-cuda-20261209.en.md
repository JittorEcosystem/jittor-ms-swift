# MergedLinear and Adapter: shared-initialization CUDA L2

[中文](c-merged-adapter-l2-cuda-20261209.md) · [English](c-merged-adapter-l2-cuda-20261209.en.md)

Independent native Steps249055.0/.1 and candidate Steps249113.3/.4 each use one RTX4090. Both exact original tests pass all phases. Native captures the original trainable adapter parameters (72 for MergedLinear,48 for Adapter); candidate replays exactly matching parameter names, shapes, dtypes and artifact hashes before the original adapted forward. Both use the same pinned StructBERT asset revision. All14 retained original operand pairs are finite CUDA float32 and pass rtol=1e-5,atol=1e-8; maximum absolute difference is 1.430511474609375e-06. Original positive/negative allclose assertions, activation/deactivation/reactivation and merge behavior remain unchanged. Candidate fallback stays zero.

Actual candidate source is1da1b1c5e1b572493fd71e52b61f7ff863c2e98a, distinct from the declared recipe2656f4954c50a72e751c86ab014083036d97bcd0. This establishes bounded L1/L2 for the original forward behaviors. There is no loss/backward/gradient assertion, optimizer or training-resume trajectory, or performance threshold in these originals. L1 is reused without double counting; two applicable L2 cases are added. No RNG-sequence, default-pin, training or performance acceptance is claimed. Runtime PR3 remains Draft and the full C goal remains unfinished.

- `tests/tuners/test_merged_linear.py::TestMergedLinear::test_swift_lora_forward`
- `tests/tuners/test_swift_base.py::TestSwift::test_swift_adapter_forward`

[Evidence / 证据](c-merged-adapter-l2-cuda-20261209.json) · [Fixture](../../tools/unit_merged_adapter_cuda_l2/run_gpu_fixture.py) · [Comparison](../../tools/unit_merged_adapter_cuda_l2/compare.py).
