# CUDA L1 · 306856.0

[tests/deploy/test_logprobs.py::test_vllm_origin](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_logprobs.py#L99)

The original test passed on one RTX 4090 on cscg-qh04. Slurm exited 0:0. JUnit reported one pass in 613.032 seconds with no failures or skips. Model discovery, non-streaming generation and streaming generation each returned HTTP 200.

This result covers only the private Jittor 2.0.2 and vLLM 0.29.0 eager configuration. The [profile notes](https://github.com/JittorEcosystem/jittor-ms-swift/commit/0123e02584de6a71ee4810568775a65210d09428) document child-process resolution. VLLM_USE_FLASHINFER_SAMPLER=0 selected the built-in sampler. The external watchdog was 810 seconds. Inputs, request parameters and test source were unchanged. All 7,615,616,512 worker parameters were Jittor tensors on cuda:0. The worker reported zero fallbacks at first execution and the parent recorded zero before and after the test.

This is an API functionality result only. Both requests returned 28622 for 123 × 234. The correct answer is 28782. The test checks neither the answer nor logprob values. The server forcibly stopped the engine during shutdown. Logs include EngineDeadError and a semaphore cleanup warning. Default compilation, numerical alignment, performance and full acceptance remain unverified.

The launch log records a successful overlay checksum check. In the archived worker, every call to `execute_model` checks that `backend_fallback` is `error` and the counter is zero before running the model. A failed check raises an exception. The worker writes its parameter report once. No counter was captured at worker exit.

In both 274249.0 and 306856.0 the two HTTP responses and printed answers preceded the shutdown trigger. The engine error followed forced termination. The client requested five log probabilities per position but did not print them, so their contents remain unverified.

Qwen/Qwen2-7B-Instruct · 39693e977abe9d530648468641ad032a02ba93f7

SHA-256

- test_logprobs.py 83bdb395a9dfe64b6cd4c54beb1c12bb5896f3d4a9541d235e25f22a5acf4c93
- official.xml 04290ebb0418edd7d2392266065f1595efaa7cd25e3d7b390ed4f65667bfabb5
- receipt.json c1f28fd199a404a81b476bda14af477909f6e4bf56daa6741ad11796ddfcddae
- worker-2386578.json d6a152da12cdcde89b48bb692828f5079a2011d28a28ca14c16fd696a05f94d4
- candidate.log 4ca19edd58e42975ba37095f76856d86401ee015c2d4dc754b1ef8ff0ad2461d
- step ca24b1bcb0a66393420c8703b1a808c048ee66c96447d725e91e805a00995a93
- devices.csv 5b75e280b6eedb4bf1727ce9b12f9751a6d65fc87044a92f9a94fcbee5c2916e
- archive-status.txt 617089d969652bffac151c9c7a5494e2acd2929ee91aded462e876116ba61d65
- overlay-89.tar.zst `8fc209d83e97ceb737a507f22554a22297527248a43f0c30bc017149ed495eef`
- overlay/vllm/v1/worker/gpu_worker.py `f8ce441d277fd527fe6f5bb93677c8b14e9f74b1ca684b276e576f7516700545`

[Direct server diagnostics](deploy-probabilities-326423.json) enabled probability printing in the original client with the same server command. Native 326422.0 and candidate 326423.0 each used one RTX 4090. Each mode returned 21 positions including the end token. Every row matched its Swift counterpart in 274132.0 and 306867.0 respectively. Across backends all 42 selected tokens matched and four top-five rankings differed. Both servers exited with code zero. Candidate fallback counts were zero before and after in the parent and at first worker execution. The exit counter for the worker was unavailable. These diagnostics did not rerun pytest.

[Full-vocabulary comparison](deploy-logits-326890.json) used one RTX 4090 per step on qh04, with eager execution, Triton attention and built-in sampling. Native 326587.0 and candidate 326890.0 matched on all 200 shared parameter and buffer entries by shape, dtype, device and FP32-expanded digest. The candidate did not list four scale buffers per layer across 28 layers. Their effect remains unknown. In each 45-row capture, rows 1–21 and 23–43 (zero-based) matched the two requests. Recomputed top-five log probabilities differed from the respective client reports by less than 0.000002. Across backends, 3,616,935 of 6,386,688 logits exceeded 0.01 + 0.01 × abs(native), with a maximum absolute difference of 0.625. Numerical parity failed.

[Prefill traces](deploy-prefill-327147.json) came from native 327099.0 and candidate 327147.0 on one RTX 4090 each. Each request covered 68 observations. Scores reproduced rows 1 and 23 of the respective historical runs using zero-based indexing. Token IDs, positions, embeddings and the first normalization matched. The first difference occurred in the packed QKV projection. Shapes were 27 × 4,608 and 11 × 4,608 with 34 and 7 violations of the above threshold. Both maximum absolute errors were 0.5. Both servers exited with code zero. The candidate parent recorded zero fallbacks before and after execution. This diagnostic adds no credit.

[QKV algorithm replay](deploy-prefill-gemm-327310.json) reused the checked first-layer weights, bias and normalized inputs. On one GPU on qh17, 327260.0 reproduced both native projections exactly with the default BF16 linear layer. None of seven variants reproduced the candidate. On one GPU on qh06, 327310.0 checked up to eight cuBLASLt algorithms with an 8 MiB workspace. Algorithm 21 with reduction scheme 4 reproduced both candidate projections exactly using eight K splits for 27 rows and nine for 11 rows. Against native, 34 and seven values still exceeded tolerance. Matching the outputs does not uniquely identify the historical algorithm or establish parity in later layers.

[Workspace replay](deploy-workspace-327345.json) on one RTX 4090 in 327345.0 traced both native BF16 QKV projections to algorithm 21 with a 1 MiB workspace. The 27-row input used three K splits with in-place reduction. The 11-row input used no split. Requesting only the first cuBLASLt heuristic with 1 MiB reproduced both projections exactly. With 4, 8 or 32 MiB, the 27-row output changed at 46,825 positions, including 38 outside tolerance with maximum absolute error 1. The 11-row output stayed identical. This finding covers only these two inputs.

[Decode replay](deploy-decode-327367.json) limited the candidate worker in 327367.0 to a 1 MiB workspace and one heuristic. Native references came from 327099.0 for prefill and 326587.0 for full scores. Each step used one RTX 4090. All 68 prefill observations matched exactly for each request. The first nine and six positions respectively had identical full logits. All 42 generated tokens matched, with three differences in ordered top-five lists. Of 6,386,688 values, 1,742,540 exceeded tolerance with maximum absolute error 0.34375. The candidate server exited cleanly with zero fallbacks. This replay omitted a complete loaded-state comparison. Numerical acceptance remains open.

[Decode traces](deploy-attention-327495.json) covered generated position ten in the first request and position seven in the second. Native 327465.0 and candidate 327495.0 each used one RTX 4090. Each reproduced all 42 historical full-vocabulary rows for its backend, with zero candidate fallbacks. Across 230 observations per position, the first differences were single values within tolerance at attention outputs in zero-based layers 2 and 1 respectively. The first tolerance violations occurred in layer 17 post-attention normalization and layer 4 QKV projection respectively. Historical KV cache contents remain unverified in this replay.

[Decode cache replay](deploy-kv-327613.json) read the valid history via the block table at the Triton attention call. Native 327566.0 and candidate 327613.0 each used one RTX 4090. The first request covered zero-based layers 2 and 16 at generated position ten. The second covered layer 1 at position seven. Queries, valid keys and values, and recorded segmentation options matched at each call, with cache lengths 36, 36 and 33 respectively. Each attention output differed at one value within tolerance. Both sides reproduced their own 42 historical full-vocabulary rows. The first difference occurred during attention with identical effective inputs. Its precise kernel cause remains unresolved.

[Native segment replay](deploy-replay-327705.json) used one RTX 4090 in 327705.0 with the three valid caches repacked in logical order. Native Triton attention with 4, 8 or 16 segments reproduced every native output exactly and differed from each candidate output at one value. The 2D path and runs with one or two segments differed from the native outputs. This probe covers three decode calls. The candidate discrepancy remains open.

[Candidate segment replay](deploy-candidate-replay-327769.json) used one RTX 4090 in 327769.0 with the same three recorded queries and caches. All nine replays with 4, 8 or 16 segments reproduced their respective candidate outputs exactly. Each differed from native at one value. Fallback count was zero. The discrepancy persisted in isolated attention calls outside the full decode loop.

[Segment reduction comparison](deploy-segments-327871.json) ran 327871.0 and 327871.1 in sequence on one RTX 4090 on qh06. Each call used three active segments out of 16 configured. Segment maxima, exponential sums and attention outputs matched exactly. Only one of 3,584 BF16 outputs differed after reduction per call. At those three positions, FP64 weighting and division using the stored segments gave values closer to the candidate. Both runtimes used Triton 3.7.1 with different compiled kernel hashes. This localizes three discrepancies without establishing sequence-level probability agreement.

[Alignment replay](deploy-alignment-329859.json) reused the three sets of active segments from 327871 on one RTX 4090 at qh04 in 329859.0. Eight offline builds varied whether the sequence count was constant, the stride integer width and the presence of 16-byte alignment metadata. Only the last factor changed the four recorded PTX instruction counts. With the candidate's dynamic count and 32-bit strides retained, supplying alignment metadata after checking the arguments matched all 3,584 native BF16 values per case. Each case differed from the prior candidate at one position. The fallback count was zero. This replay covers only the reduction.
