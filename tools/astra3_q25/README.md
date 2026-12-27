# Qwen2.5-VL-3B-Instruct isolated Jittor probes

These two opt-in profiles target the ff512877 image and video cases in
`tests/test_align/test_vllm_vlm.py`. Neither profile installs a global default.
Use separate processes. Leave the official requests, model weights, source,
generation parameters and assertions intact.

* Image only, `test_qwen2_5_vl`. Call `image_conv.activate` after staging a fresh
  compatible vLLM 0.29.0 overlay and before importing vLLM. The function checks
  the exact overlay revision and changes only the patch embedding's projection
  to use the existing Conv3d path. The worker inherits that private overlay.
* Video only, `test_qwen2_5_vl_video`. Call `video_aa.install_video_profile`
  before installing the local URL resolver. The process-specific video reader
  uses separable cubic filtering on the original decoded uint8 frames. All
  arithmetic is computed from the input. No reference activations are used.
  The profile rejects other frame sizes and modes. The original reader remains
  available through the vision_process module.
* `verify_profile.py REF CANDIDATE [--video]` compares complete tensor digests
  recorded at each observed layer. A mismatch or missing record fails this
  diagnostic. The diagnostic cannot certify an official pytest pass.

For this single-video request only, call `video_fps.single_video_inputs`
at the Swift-to-vLLM boundary. The installed processor requires a scalar
sample rate. Preserve the one rate supplied by Swift without resampling or
editing the source request. The function returns a shallow copy and leaves
the original list, video tensor and token sequence untouched.

Use `video_wire.tensor_bytes(arr, tensor.dtype, tensor.nbytes)` in place
of the untyped NumPy byte export in the video process's private Jittor Var
serializer. It preserves the BF16 wire dtype and rejects unexpected sizes
or inexact expansion. The public library and other profiles are unchanged.
