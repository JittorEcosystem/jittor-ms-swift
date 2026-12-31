# Qwen2.5-Omni

## CUDA v2 · scoped task output

Native 314248.0 and candidate 315450.0 passed the original pytest. The earlier preprocessing differences below are retained. Independent native 319431.0 and candidate 316017.0 ran the official inference helper with corrected inputs, without rerunning pytest. The official video test requires a nonempty response and does not run the commented audio request. The corrected offline FP32 digests for all 18 frames matched. Both replies describe a child wearing glasses and reading a book on a bed.

[Four single-GPU records](v2-media-319512.json) distinguish the original JUnit results from the later captures. Preprocessing digests come from offline checks of the same entry points. Model, precision, request and engine budgets matched. All scores across 64 steps per backend were finite. Candidate fallback counts were zero throughout. The first token difference was at step 27. The test returns no scores. Acceptance covers the stated task output only. Additional numerical L2 still failed. Training, recovery and performance targets do not apply.

## Earlier runs

`tests/test_align/test_vllm_vlm.py::test_qwen2_5_omni`

314248.0 (cscg-qh04, 15332 MiB) · 315450.0 (cscg-qh04, 16671 MiB)

The official assertion checks for a nonempty video response. The audio request is commented out. Both runs used the same baby.mp4, BF16, an 8192-token limit, 0.6 GPU memory utilization, eager execution and a 9 GiB CPU weight offload setting. The candidate used Triton Attention, synchronous scheduling, the audio tower path without optional FA2, scalar message handling and corrected MRoPE position writes. Offline checks with Decord produced 18 frames at 364×644 on both sides. After uint8 conversion, 25.5165% of channel values differed with a maximum absolute difference of 11. Native shutdown reported a resource tracker warning. The candidate logged optional library import and host cache cleanup warnings. Response equality was not verified.

Native and candidate steps each passed the upstream assertion on one RTX 4090. Memory figures above are sampled peaks. The candidate parent reported zero fallbacks at exit. Worker checks cover startup only. Token scores were not collected. This functional result grants neither L2 nor pinned acceptance.

[JSON](cuda-unit-315450.json) · [21c6b9e](https://github.com/JittorEcosystem/jittor-ms-swift/commit/21c6b9edbd5d47c42417fc0a6d384e651a513220)

## Separate score comparison after antialiasing

Omni kept FP32 through both axes and rounded once across all 18 frames. Both traces exclude incomplete prefill. Offline preprocessed arrays matched byte for byte. Native V2 and candidate V1 ran in 316067.0 / 316017.0, respectively, each on one RTX 4090. Both exited zero with 64 rows and the candidate recorded zero fallbacks at every step. These probes invoked the original inference helper without rerunning pytest.

The first token mismatch was at position 13 (one-based). For IDs 11 / 323, native scores were 23.5 / 23.5 and candidate scores were 23.5 / 23.625. Only the first 13 steps shared a prefix, including the divergent sample. Using the native reference and diagnostic absolute and relative tolerances of 0.01 each, 1,124,801 / 1,976,832 values exceeded tolerance. Maximum absolute error was 0.5. L2 and pinned acceptance remain open.

[Per-step data](vlm-score-316067.json) · [Probe code](https://github.com/JittorEcosystem/jittor-ms-swift/commit/d386d8ac0ebcd9dedc5ab9c00951449b87831442)

## Synchronous V1 comparison

[Native 319431.0](omni-v1-319431.json) ran on one RTX 4090 on qh04 for 132 seconds with a sampled peak of 15,150 MiB. This comparison reused candidate 316017.0 without rerunning pytest. Both used synchronous V1, Triton decoder attention, LBNHC and 9 GiB weight offload. After sampling, both native runs recorded forced EngineCore termination and semaphore cleanup warnings.

Both sides selected 323 at step 13. The first token mismatch occurred at step 27. Native scores for tokens 2922 and 1602 were 15.3125 and 15.25 respectively, so native selected 2922. Only these two tokens tied for the highest candidate score of 15.25 and the candidate selected 1602. Later prefixes differed and were excluded from score comparisons.

Over the first 13 steps, scores outside tolerance fell from 1,124,801 to 982,885 of 1,976,832. Across the 27 comparable steps in the new comparison, 2,050,207 of 4,105,728 scores exceeded tolerance starting at step one. The tie explains the step 27 selection only. L2 and pinned acceptance remain open.
