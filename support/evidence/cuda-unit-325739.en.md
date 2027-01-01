# Transformers batch deployment · CUDA L1

[tests/deploy/test_dataset.py::test_pt](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_dataset.py#L44)

[Native 318977.0](transformers-dataset-318977.json) and [Jittor 325739.0](cuda-unit-325739.json) each passed one official pytest on a single RTX 4090. Both printed 1000. All 1,000 generation requests per run returned HTTP 200 with choices. The upstream test prints the response count.

Both runs used the same Qwen2-7B-Instruct BF16 weights, Transformers 5.13.0 and existing dataset routing adaptation. Test source, inputs and request settings were unchanged. Temperature was 0.8 with seed 42 and a 256-token limit. Candidate 319106.0 completed 446 requests before its 55-minute timeout. The rerun used a 150-minute Slurm limit and isolated caches. It took 4,809 seconds on qh08 with 15,557 MiB sampled peak GPU memory. Jittor 2.0.2 reported zero fallbacks before and after pytest in the parent and at startup and response 1,000 in the server. The server completed shutdown before the resource tracker reported one semaphore to clean up.

Ordered first-choice text digests showed 477 empty or missing texts on both sides, 37 empty only on native and 46 empty only on Jittor. Of the remaining pairs, 9 matched and 431 differed. All 523 empty Jittor texts had one completion token and stop status. Token IDs were unavailable. Of the 477 nonempty texts, 464 ended with stop and 13 reached the length limit. Acceptance covers the original batch API workflow only. Text quality, numerical parity and performance remain unverified.
