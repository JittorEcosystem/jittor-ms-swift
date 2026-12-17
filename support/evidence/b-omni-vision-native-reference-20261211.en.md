# B-group Native reference for the Omni image test

[中文](b-omni-vision-native-reference-20261211.md) · [English](b-omni-vision-native-reference-20261211.en.md)

The unchanged MS-Swift `ff512877` node `tests/test_align/test_template/test_vision.py::test_qwen2_5_omni` passed in genuine PyTorch. This records the Native reference only. The Jittor candidate and independent L2 remain incomplete; no candidate level or complete-node count changes.

## Configuration and execution

- [Pinned upstream source](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py), SHA-256 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`.
- Exact model `Qwen/Qwen2.5-Omni-7B`, revision `966424e71a6ef4669fbba56d958f0ed23a5d17ab`. Verified full shard hashes were reused after file identity checks; all 13 runtime files were hashed again. No asset substitution or download occurred during GPU allocation.
- Genuine PyTorch `2.13.0+cu130`, Transformers `4.56.2`, with Jittor imports blocked. Original constructor arguments and `enable_audio_output=True` were retained, including thinker, talker and FP32 token2wav.
- Slurm **256447.0**, qh10, **one RTX 4090**. Job and Step completed `0:0`; JUnit reports **1 passed, 0 skipped, 0 failures and 0 errors**.

All parameters were observed on logical `cuda:0`: 1,346 thinker BF16 parameters (17,863,627,776 B), 293 talker BF16 parameters (2,702,720,512 B), and 808 token2wav FP32 parameters (1,796,205,056 B). A separate 32-element FP32 RoPE buffer explains the additional checkpoint tensor; it is not counted as a parameter.

## Original assertion and output coverage

The original test body, helper, seed42, `max_tokens=128`, temperature0 and repetition_penalty1 were preserved. Both default and jinja templates completed the greeting and original cat-image request. Two four-message histories and four INPUT_IDS records remain in the raw log. The final image responses were identical, 35 characters each, satisfying the original `assert response == response2`. A local proxy served the exact original image bytes at the unchanged URL (SHA-256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`). The fixture only restored main imports and Slurm visibility, resolved exact local assets, and inspected constructor metadata; it installed no forward hooks or mathematical overrides.

Job elapsed time was 46 seconds. PyTorch peak allocated memory was **22,686,735,360 B**, and peak reserved memory was **22,972,203,008 B**. These are scheduling records, not L4 acceptance; the original source has no performance threshold. This single run does not establish the candidate's memory needs or other configurations.

The [machine receipt](b-omni-vision-native-reference-20261211.json) records the exact node, Step, GPU count/device, parameter groups and hashes of raw evidence retained outside the repository. All 16 archived files were hash-verified. Raw logs, JUnit, caches and models remain outside the repository. Candidate CUDA execution, independent numerical alignment and default installation remain unverified.
