# RealWorldQA quality check on ten items

`tests/eval/test_eval.py::test_eval_mllm` · Qwen2.5-VL-3B-Instruct · VLMEvalKit · 1 × RTX 4090

| Step | CUDA | HTTP 200 before / after scoring | Overall |
|---|---|---:|---:|
| PyTorch `250619.0` | cscg-qh13 | 10 / 0 | 0.7 |
| Jittor `254758.0` | cscg-qh11 | 0 / 71 | 0.0 |
| Jittor `280202.0` | cscg-qh04 | 10 / 0 | 0.7 |

The earlier candidate log recorded its first successful response after scoring and the shutdown message. This run retained Swift `a318bf5d` and Jittor `e436258b` and used an existing loopback client with a 1,200-second read timeout. It read the evaluation arguments from the test file matching the `ff512877` digest and called eval_main with the original first ten items, temperature 0.1, 128-token limit and scorer. It did not rerun pytest.

The question, prediction and score rows were checked individually. Indices 1 through 7 were correct. Indices 0, 8 and 9 were incorrect. The original native run 250619.0 retained only the aggregate score. Sampled peak memory was 9127 MiB. Historical L1 and pinned full acceptance counts are unchanged. See the [verification record](g-astra2-realworldqa-20261220.json).

## Per-item verification

Native run 284015.0 exited during initialization because OpenCompass was unavailable. Step 284026.0 ran for 41 seconds on one RTX 4090 on cscg-qh06 using the Swift source configuration from 280202.0, including backend-specific dependency loading and Qwen generation position handling. The test file matched the ff512877 digest. The check collected the missing native tables through eval_main without rerunning pytest or the candidate.

Questions, choices, reference answers, predictions and scores matched for indices 0 through 9. Each backend answered seven correctly. This check covers output quality. Per-token scores and intermediate tensors still require CUDA L2 verification.
