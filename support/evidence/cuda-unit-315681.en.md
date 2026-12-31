# Qwen2-Audio

## CUDA v2 · scoped acceptance

Native 315541.0 and candidate 315681.0 passed the single-GPU test. The test returns an audio description. Both backends passed the exact transcription assertion. Independent captures matched in reply and all 17 IDs through EOS. One native row after EOS is outside the response. Coverage is limited to Swift resampling at 16 kHz.

Independent captures 316111.0 and 316112.0 each contained 2,652,544 valid scores, all finite. The candidate pytest used fail-on-fallback and reported zero parent fallbacks on exit. The separate candidate capture recorded zero fallbacks at every step. [Devices and digests](v2-infer-output-320777.json)

Acceptance covers the official response in the documented configuration. The test does not return scores or require training, restoration or performance targets. Additional score comparisons still fail at the original tolerances. No numerical L2, L3 or L4 credit is added. Earlier stage results follow.

`tests/test_align/test_vllm_vlm.py::test_qwen2_audio`

315541.0 (cscg-qh04, 14730 MiB) · 315681.0 (cscg-qh04, 15580 MiB)

Swift resampled the original weather.wav to 16 kHz with librosa for the upstream request. Preflight matched all 32,800 samples, 51 audio tokens and 82 expanded tokens. Both sides used BF16, eager execution, an 8192-token limit and 0.6 GPU memory utilization. Native CPU offload was capped at 9 GiB for MLP weights. The candidate used a 13 GiB cap including attention projections and used Triton attention. Direct UVA access was disabled. Both earlier runs with default resampling failed the assertion.

Native and candidate steps each passed the upstream assertion on one RTX 4090. Memory figures above are sampled peaks. The candidate parent reported zero fallbacks at exit. Worker checks cover startup only. Token scores were not collected. This functional result grants neither L2 nor pinned acceptance.

[JSON](cuda-unit-315681.json) · [8f3a06f](https://github.com/JittorEcosystem/jittor-ms-swift/commit/8f3a06f108d8a385b4e4e76397a5a9da1dbc55f7)

## Separate score comparison

Native 316111.0 and candidate 316112.0 retained their respective offload settings above. Each exited zero on one RTX 4090. Sampled peaks were 14,730 and 15,580 MiB. The probes called the original inference helper without rerunning pytest. Both responses matched all 57 characters in the upstream assertion. The candidate recorded zero fallbacks at every sample.

Both sides selected identical tokens over 17 steps through EOS 151645. The native trace includes one additional post-EOS sample, ID 198, retained separately from the response. With native scores as reference and diagnostic absolute and relative tolerances of 0.01 each, differences exceeded tolerance from the first step. Across the 17 steps, 1,271,185 of 2,652,544 scores exceeded tolerance. Maximum absolute error was 0.625. L2 and pinned acceptance remain open.

[Per-step data](vlm-score-316111.json) · [Probe and checks](https://github.com/JittorEcosystem/jittor-ms-swift/commit/62c5aeff86b91e5a6177c9dbb3cbd2e3588188fa)

## Matched runner and weight offload

[Native 319426.0](audio-v1-319426.json) ran on one RTX 4090 on qh04 for 144 seconds with a sampled peak of 14,986 MiB. This comparison reused candidate 316112.0. Both sides used V1, synchronous scheduling, Triton attention, LBNHC layout and the same 13 GiB offload settings. In all three runs, the process manager waited about five seconds after sampling and then forcibly stopped EngineCore. The resource tracker also reported one leaked semaphore in 319426.0.

All 17 tokens through EOS and the response still matched. With unchanged tolerances, 1,283,823 of 2,652,544 scores exceeded tolerance. Maximum absolute error was 0.453125. Compared with the previous reference, 315,005 scores moved within tolerance and 327,643 moved outside. Even where both native scores were identical, 227,050 candidate scores exceeded tolerance. Pytest was not repeated. L2 and pinned acceptance remain open.

## Candidate scores with CUDA 13 libraries

[Candidate 320473.0](audio-runtime-320473.json) reused native run 319426.0. It took 154 seconds on one RTX 4090 on qh06 and peaked at 15,580 MiB in sampled memory use. The scoring process verified the CUDA runtime, cuBLAS and cuBLASLt file hashes and reported zero fallbacks across 17 steps. After the scores were saved, the process manager forcibly stopped EngineCore. The job exited with `0:0`.

The response and all 17 tokens through EOS still matched. Compared with candidate 316112.0, 648,325 scores moved within tolerance, 350,542 moved outside and 635,498 stayed outside. In total, 986,040 of 2,652,544 scores exceeded tolerance. The maximum absolute error rose from 0.453125 to 0.5. Only scores were collected. Pytest was not rerun. L2 and pinned acceptance remain open.
