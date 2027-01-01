# Llama 3.2 Vision 11B · CUDA L1

[tests/test_align/test_template/test_vision.py::test_llama_vision](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py#L323)

[Paired results](llama-vision-327488.json) show one official pytest pass each for PyTorch 327454.0 and Jittor 327488.0, using one RTX 4090 per run. Both used Transformers 4.51.3, the same 17 files for LLM-Research/Llama-3.2-11B-Vision-Instruct and the original cat image. All 10,670,220,835 parameters were on one GPU in BF16.

The runner restricted visibility to the Slurm allocation, resolved the model and original image locally and supplied the inference and logging objects the upstream function expects. The candidate used Jittor 2.0.2 with an isolated compatibility overlay and an FX pytree interface. Fallback counts were zero before and after execution. The test source and assertion were unchanged.

Each backend ran a two-turn conversation with both Swift and Jinja. The greetings matched between templates on each backend. Wording differed across backends, with 35 characters on PyTorch and 34 on Jittor. All four image replies were “这是一只小猫。” (This is a kitten), satisfying the original assertion on second-turn template equality. Acceptance covers template functionality for this configuration only. Generated token IDs were unavailable. Numerical alignment and performance were not assessed.
