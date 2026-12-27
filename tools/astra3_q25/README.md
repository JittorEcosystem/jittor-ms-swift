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

## Optional first-block RMSNorm probe for the image profile

Build on the login host with the same CUDA 12.2 toolchain and CUB headers
as the matched candidate. Place the shared library alongside visual_rms.py.

```bash
nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler -fPIC -shared q25_rms.cu -o q25_rms.so
nvcc -O3 -std=c++17 -arch=sm_89 probe.cu -o probe
```

The standalone probe expects the 2916 x 1280 window-reordered activations
and 1280-element original gain vector, both in contiguous little-endian BF16.
Run the following only inside an allocated single-GPU step.

```bash
./probe input.bin weight.bin output.bin
```

The reference is the captured first visual norm output. Compare all BF16
values before enabling the integration. Call visual_rms.activate immediately
after image_conv.activate. This diagnostic replaces only the first visual
block's norm1 and norm2 forward methods. Its residual path performs an
explicit BF16 addition before normalization. It never changes model weights.
The kernel follows the reduction geometry and two BF16 roundings of
[vLLM 0.7.3](https://github.com/vllm-project/vllm/blob/v0.7.3/csrc/layernorm_kernels.cu).
Inference only, eager execution, one visible CUDA device. The isolated
operator comparison does not establish equivalence of any subsequent layer.

## Separate video projection and first norm probe

Use `python stage_video.py NEW_DIRECTORY` to stage the video-only entry
points. Place the same offline-built q25_rms.so next to the staged modules.
Call video_image_conv.activate then video_visual_rms.activate using the
exact video node in a new overlay. Only norm1 of the first visual block is
included. The video operator fixture uses 10764 rows in place of 2916 in
probe.cu. For a single prefill observation of the 2716-token video prompt,
the diagnostic uses max_num_batched_tokens=3072, keeping max_model_len=8192.

## First visual attention block

Run `python stage_attention.py NEW_DIRECTORY` for the image probe or add
`--video` for the video probe. Use the same isolated profile activation
and RMSNorm library as above. In that new directory run
`bash build_attention.sh` offline with the four paths specified in the
script. It checks the exact BF16 object and matching headers. The wrapper
accepts only one visible device and the corresponding single input grid.
It uses the model's own QKV and projection and computes rotary frequencies
from grid coordinates in FP32. The noncausal head-96 specialization handles
the logical head width of 80. No captured values enter the model.

Native vLLM 0.7.3 used xFormers for vision. Step 310102.0 reproduced its
first attention context on both inputs. CUDA replay 310157.0 differed on
312 image and 286 video elements. Computing the exponent by multiplication
with the rounded reciprocal of 40 restored exact equality in 310235.0.
This is an operator result only. The complete model requires separate checks.

For the second video normalization diagnostic, pass both `--video` and
`--video-norm2`. In 310418.0 the projected output and the BF16 residual
matched the reference, while 96 elements of the next normalization differed.
Step 310503.0 verified all 13,777,920 outputs with the original second
normalization weight and the confirmed residual. This option affects
only the first visual block in the staged video directory.

For the first seven video window blocks, append `--first-windows` to
`--video --video-norm2`. Step 310614.0 matched the native BF16 output
digests for blocks 0 through 6. The first mismatch was block 7, which
uses full attention. The first generated token still differed. This
diagnostic does not modify blocks 7 through 31 or the language model.

## Image block 0 output projection

Stage with `--image-projection` in the image profile only. Build offline
with CUDA 12.2 using `nvcc -O3 -std=c++17 -arch=sm_89 -shared -Xcompiler -fPIC projection.cu -lcublasLt -o projection.so`.
The isolated worker checks cuBLASLt 12.2.5. Step 311082.0 replayed the
original 2916 by 1280 input with the original projection parameters.
The bias epilogue matched all 3,732,480 BF16 values. Applying bias after
a BF16 intermediate differed on 1,322,473 elements. Applying bias
after FP32 output differed on 1,557,628. The model path selects only
the verified fused mode. No video projection changes are included.

### Video visual blocks

Use `stage_attention.py DEST --video --all-video` for the isolated video
diagnostic. This option enables both visual norms and uses the validated
attention implementation on 28 windowed blocks and four global blocks.
Blocks 7, 15, 23 and 31 each use nine sequences of 1,196 positions. Other
profiles retain the earlier window kernel.

On one RTX 4090, Step 311193.0 matched the reference digests from 309393.0
for the pixels, patch projection and all 32 visual blocks. The merger was
the first differing observation. The first generated token was 785 and the
reference was 32. This diagnostic failed and gives no official test credit.

### Image visual blocks

Use `stage_attention.py DEST --all-image` for the isolated image diagnostic.
It uses 49 local windows or one 2,916-token segment, with fused output
projection bias. Step 311310.0 matched all 3,732,480 reference values in
the global attention operator. On one RTX 4090, Step 311380.0 matched all
32 visual block digests and the first 15 generated IDs from 307233.0.
The merger still differed. The successful diagnostic exit does not certify
layer equivalence or the original test.

### Patch merger diagnostics

Run `stage_merger.py DEST video` or `stage_merger.py DEST image` in a
fresh directory. Build the stage-specific library inside that directory
with CUDA 12.2 before requesting a GPU.

```sh
nvcc -O3 -std=c++17 -arch=sm_89 -shared -Xcompiler -fPIC merge.cu q25_rms.cu -lcublasLt -o merge.so
```

The two profiles use distinct row counts. Both require cuBLASLt 12.2.5,
the corresponding visual block libraries and the BF16 input from the live
model. The runtime does not consume captured reference activations.
Steps 311504.0 and 311551.0 matched the respective native norm, first
linear, GELU and final linear outputs. In video Step 311519.0, all 36
observations up to and including the visual projection agreed. The first
language block differed and the original assertion remains unverified.
