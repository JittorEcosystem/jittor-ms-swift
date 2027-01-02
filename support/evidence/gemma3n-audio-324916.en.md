# Gemma 3n E4B audio templates · CUDA L1

[The pinned test](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_audio.py#L69-L76) requires identical Swift and Jinja replies from the same engine. [Paired receipts](gemma3n-audio-324916.json) cover PyTorch 283176.0 and Jittor 324916.0 on one RTX 4090 each on qh04. Each pytest run passed one test with no errors, failures or skips. Jittor reported zero fallbacks.

Both runs used the same model revision, Transformers 4.57.6 and the original guess_age_gender.wav. The harness restricted visibility to the Slurm allocation, resolved local assets and provided the Swift symbols used by the test. The helper set seed 42, temperature 0 and a 128-token limit. After loading, Jittor used a dedicated CUDA path for cached single-token decoding, with 43 calls per request. Prefill used the original path. This review reused both runs.

All four requests matched on inputs, generation settings, 44 generated IDs and the full reply. Each transcribed the repeated sound as “ja” and explained that gender could not be inferred from the voice. Acceptance covers template functionality only. The [earlier transcription difference](a-gemma3n-20261218.en.md) remains recorded.

All 1,676 parameters and 184 buffers matched. Each of the global and local rotary frequency buffers differed by one FP32 ULP at one index. All 11,545,600 scores per template were finite. With the original absolute and relative tolerances of 0.01 each, 4,185,208 scores per template exceeded tolerance. Maximum absolute error was 0.7890625. The independent L2 check failed. The test has no training, backward or resume stage and makes no performance claim.
