# GLM-4V-9B

## CUDA v2 · scoped task output

Native 315125.0 and candidate 315396.0 passed the original pytest. The earlier preprocessing differences below are retained. Independent native 319512.0 and candidate 315929.0 ran the official inference helper with corrected inputs, without rerunning pytest. The test prints an image description. After the preprocessing fix, offline digests of 3,763,200 pixel values matched. Both backends used 512 KV blocks and described a fluffy kitten with black and white markings.

[Four single-GPU records](v2-media-319512.json) distinguish the original JUnit results from the later captures. Preprocessing digests come from offline checks of the same entry points. Model, precision, request and engine budgets matched. All scores across 64 steps per backend were finite. Candidate fallback counts were zero throughout. The first token difference was at step 51. The test returns no scores. Acceptance covers the stated task output only. Additional numerical L2 still failed. Training, recovery and performance targets do not apply.

## Earlier runs

`tests/test_align/test_vllm_vlm.py::test_glm4v`

315125.0 (cscg-qh04, 14918 MiB) · 315396.0 (cscg-qh04, 14020 MiB)

Both runs used BF16, a 4096-token limit, 0.6 GPU memory utilization and a 16 GiB weight offload setting. The candidate used LBHNC, 512 KV blocks of 16 slots and synchronization at initial allocation and mapping. Both produced nonempty responses with 1612 prompt tokens and 64 generated tokens. Preprocessed pixels and wording differed. The candidate logged forced EngineCore cleanup after pytest passed. The illegal access with the default block count remains unresolved.

Native and candidate steps each completed the upstream test, which prints the response without a text assertion on one RTX 4090. Memory figures above are sampled peaks. The candidate parent reported zero fallbacks at exit. Worker checks cover startup only. Token scores were not collected. This functional result grants neither L2 nor pinned acceptance.

[JSON](cuda-unit-315396.json) · [903f08c](https://github.com/JittorEcosystem/jittor-ms-swift/commit/903f08ca830e66df6522b9a3920bac345c09bbd7)

## Separate score comparison after antialiasing

GLM used fixed-point rounding on both axes. The candidate logged a forced engine cleanup after recording the scores. Offline preprocessed arrays matched byte for byte. Native V2 and candidate V1 ran in 316066.0 / 315929.0, respectively, each on one RTX 4090. Both exited zero with 64 rows and the candidate recorded zero fallbacks at every step. These probes invoked the original inference helper without rerunning pytest.

The first token mismatch was at position 51 (one-based). For IDs 24161 / 6414, native scores were 36.25 / 36.0 and candidate scores were 36.0 / 36.0. Only the first 51 steps shared a prefix, including the divergent sample. Using the native reference and diagnostic absolute and relative tolerances of 0.01 each, 1,400,007 / 7,729,152 values exceeded tolerance. Maximum absolute error was 1.0. L2 and pinned acceptance remain open.

[Per-step data](vlm-score-316066.json) · [Probe code](https://github.com/JittorEcosystem/jittor-ms-swift/commit/d386d8ac0ebcd9dedc5ab9c00951449b87831442)

## Synchronous V1 with fixed cache blocks

[Native 319512.0](glm4v-v1-319512.json) ran on one RTX 4090 on qh09 for 192 seconds with a sampled peak of 13,194 MiB. This comparison reused candidate 315929.0. Both used synchronous V1, Triton decoder attention, LBHNC layout, 512 blocks of 16 tokens and a 16 GiB weight offload setting. Both recorded forced EngineCore cleanup after score capture. The new native run also reported a semaphore cleanup warning.

Both native references first differed from the candidate at step 51. Both assigned 36.25 to token 24161 and 36.0 to token 6414. These two tokens tied at 36.0 for the highest candidate score and the candidate selected 6414. Across the first 51 steps, 1,613,695 of 7,729,152 scores exceeded tolerance, an increase of 213,688. Even where the native references agreed exactly, 171,595 candidate scores exceeded tolerance. Pytest was not repeated. L2 and pinned acceptance remain open.
