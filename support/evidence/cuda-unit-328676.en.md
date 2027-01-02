# Step3-VL-10B · CUDA L1

[tests/test_align/test_template/test_vision.py::test_step3_vl](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py#L1223)

The [paired runs](step3-vl-328676.json) used one RTX 4090 each for PyTorch 328375.0 and Jittor 328676.0. Both used Transformers 4.57.6, the same 21 model files and the original beach image. The harness respected Slurm visibility, resolved the model and image offline and provided the inference and logging objects used by the official functions. Test bodies, generation settings and assertions were unchanged.

Jittor 2.0.2 used antialiased resizing and 47 independent nonpersistent rotary caches. Earlier candidate 328422.0 diverged at token 31. The isolated loader retained checkpoint BF16 for two LayerScale.gamma parameters in each of 47 blocks where FP32 placeholders suggested promotion. All 10,171,750,144 parameters on both sides were BF16 after loading. Candidate fallback count was zero.

All four Swift and Jinja calls had identical 1182-token inputs, temperature 0 and repetition penalty 1. Each reached the 128-token limit with identical text describing a person and dog high-fiving on a beach. Candidate first-step logits matched across templates. The maximum first-step difference across runtimes was 0.25 and all 128 greedy choices matched. Acceptance covers template functionality only. L2 and performance are unverified. Backward, training and recovery do not apply to this inference test.
