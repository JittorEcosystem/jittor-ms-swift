# Video prefill experiment

Only for the Jittor configuration of `tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl_video` at ff512877 with Qwen2.5-VL-3B-Instruct. Stage this directory's video_fps.py in the private run directory in place of the earlier adapter. The earlier profile stays unchanged.

The decoded frames already have their final sampling rate. Pass this information as metadata so the processor can recover seconds per temporal patch without sampling again. The single-video adapter preserves the frame tensor, prompt, and original sample rate. On the recorded 18-frame input, the two prefill traces (311633.0 and 311630.0) differ at 2392 temporal positions. Offline tests through the processor and vLLM's InputProcessingContext reproduce the old positions before the change and the native positions after it, each over 8148 coordinates. This is not an end-to-end CUDA claim.
