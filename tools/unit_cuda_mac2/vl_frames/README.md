# Qwen2-VL video encoder

For vLLM 0.29.0 only, verify that vllm/model_executor/models/qwen2_vl.py has SHA-256 ccb2f276638582d6a117a0a522dbaf69cba8a21ddf2950ca02221f4367c64338. Apply temporal.patch to a private copy. Keep the original module as original.py next to equivalent.py. Load only the private module in the test process before running the boundary regression.

The encoder forms one attention sequence per temporal patch group. Groups stay intact even if one exceeds 32,768 spatial patches. Each group repeats its spatial positions. When several groups are present, a batch contains only complete groups. The merge reads contiguous groups of four spatial patches. The patch does not change input resolution, temporal grouping, frame order or the 32,768 language token limit.

equivalent.py checks the original metadata and partition order with a deterministic position table, small-sequence attention and a sequence-local reduction for long sequences. It cannot establish end-to-end numerical equivalence. The original image request does not enter the batching branch. A CUDA result must record the actual grid used for the video memory profile.
