# B Omni frontend components and original-case boundary

Pinned upstream: `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`. Node: `tests/test_align/test_template/test_vision.py::test_qwen2_5_omni`.

[Source PR4](https://github.com/King-Wood-Shen/jittor/pull/4) merged the metadata fix into `cuda` at `40ad8315dde493af7385a08aa1aa74ce246f99fa`; all ten files were read back byte-for-byte. It publishes distribution metadata for the existing Jittor torchvision facade using its own version and identity. Transformers availability detection and model mathematics are unchanged.

All 24 related filesystem structure checks passed on Python 3.11, together with wheel/sdist contents, actual extracted-wheel deployment, manifests and layout checks. Step `256664.0` verified C617 and actual CUDA/cuBLAS on one RTX 4090, with zero fallback. Step `256664.1` constructed the real `Qwen2_5OmniProcessor` and default `Qwen2VLImageProcessorFast`; the original cat image produced `[2916,1176]` pixels and `[1,54,54]` grid. The preprocessing tensor device was not recorded, so this grants no separate CUDA numerical acceptance.

The unchanged original case loaded all five weight shards and materialized every retained module parameter on CUDA0, then failed the strict dtype gate: five thinker parameters, totaling 6,914,560 elements, were FP32 instead of the independent Native BF16 dtype. The other 8,924,899,328 thinker elements were BF16; talker and the original FP32 token2wav were retained. Inference had not started; no OOM was established. JUnit reports one failure and zero skips. The sampled 22,212 MiB process peak is a loading-stage lower bound, not L4 evidence.

Reuse [Native 256447.0](b-omni-vision-native-reference-20261211.en.md). Original configuration, inputs and assertions remain intact. Candidate L1/L2, complete-node and default-install acceptance remain open; all acceptance counts are unchanged. All 42 archived files were SHA256-verified; raw logs and large files remain private. See the [structured evidence](b-omni-frontend-components-20261212.json). The convolution construction dtype gap is repaired and retested independently.
