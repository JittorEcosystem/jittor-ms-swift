# Video prefill experiment

Only for the Jittor configuration of `tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl_video` at ff512877 with Qwen2.5-VL-3B-Instruct. Stage this directory's video_fps.py in the private run directory in place of the earlier adapter. The earlier profile stays unchanged.

The decoded frames already have their final sampling rate. Pass this information as metadata so the processor can recover seconds per temporal patch without sampling again. The single-video adapter preserves the frame tensor, prompt, and original sample rate. On the recorded 18-frame input, the two prefill traces (311633.0 and 311630.0) differ at 2392 temporal positions. Offline tests through the processor and vLLM's InputProcessingContext reproduce the old positions before the change and the native positions after it, each over 8148 coordinates. This is not an end-to-end CUDA claim.

## Complete video prefill

This revision covers all 36 decoder layers. The validation sequence is 311852.0 (input RMSNorm and rotary), 312102.0 (causal attention), 312317.0 (post-attention RMSNorm), 312349.0 (15 first-layer digests) and 312450.0 (110 prefill digests). Use the measured BF16 order and the causal 64 by 64 kernel for 2716 prefill tokens only. The attention backend remains responsible for the KV write. The original MLP activation remains in use. The extension restores the original methods in a finally block before decoding.

Compile decoder.so from q25_rms.cu and rotate.cu and post.so from post.cu with CUDA 12.2, C++17, -O3, -arch=sm_89, -shared and -Xcompiler -fPIC. Build fast.so from decoder_attention.cu with the same flags plus --expt-relaxed-constexpr --use_fast_math, FlashAttention 2.8.3 headers, CUTLASS, and the Jittor shim Philox declarations. Place the libraries next to decoder_profile.py in the private configuration. Use extension.VideoExtension only for this video configuration. Call install_video_prefill once on the worker after initialization. No code here modifies the upstream tests or changes the default backend.
