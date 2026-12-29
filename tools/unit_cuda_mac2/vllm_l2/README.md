# GLM-4V and Qwen2.5-Omni score probes

These launch modules collect a separate trace of the pinned Swift helper on
ff512877. They do not rerun pytest or change its recorded result. Use gn29
(native) and gc29 (Jittor) for GLM, on29 and oc29 for Omni. Each directory
is the working directory of its own process. Supply the corresponding
vllm_offload environment, offline model cache, local cat.png or baby.mp4,
S (source root), SIDE (native or candidate), OUT (empty output directory),
B_ALLOCATED_UUID and B_NATIVE_TORCH_ROOT for the native process.
Use one Slurm-visible CUDA device, with UVA offloading disabled. Do not use
Python optimization flags that disable assertions.

For gc29 export the pinned upstream implementation into the working directory
before the offline check. The adapter verifies the digest before loading it.

```sh
git -C "$JITTOR_SRC" show b3b191f3fdf21aa094749e6fae1058ea70c934e4:python/jittor/nn/functional/interpolation.py > upstream_interpolation.py
```

GLM uses fixed-point rounding on both axes. Omni keeps FP32 through both
passes and rounds only after the final pass. Compare the complete offline
input arrays with the native reference before collecting CUDA traces.
The candidate uses eager execution and Triton attention. Both sides retain
the model-specific offload setting. These are scoped runs.

Run `python check_compare.py` for synthetic integrity tests, then
`python compare.py NATIVE_STEP_DIR CANDIDATE_STEP_DIR` for a matched pair.
The tool verifies all rows, including the unused tail, and compares logits
up to and including the first divergent sample. The 0.01 absolute plus
0.01 relative diagnostic uses native scores as reference. Review the
allocation, source, model, preprocessing, backend and exit receipts separately.
No acceptance level is assigned by this tool.

For a native V2 runner use gn29v2/scores.py in place of gn29/scores.py,
and on29v2/scores.py in place of on29/scores.py. V2 takes a separate sampler
path. Only direct calls from GPUModelRunner.sample are recorded. Omni can
span several prefill chunks. Use oc29b/scores.py in place of oc29/scores.py
for the V1 candidate. The V1 discard mask and V2 emitted count distinguish
a non-final prefill chunk from a generated token. The sampler itself is
called exactly once in either case. Run filter_check.py from this directory.

The final native variant for both models is native/scores.py. V2 kernel
warmup also reaches the regular sampler, even without draft tokens.
The driver writes engine.json in a fresh Step directory only after engine
initialization returns. Calls before that marker pass through unchanged.
The offline probe uses a fresh temporary output directory to exercise
both sides of this boundary. The earlier variants above are retained to
identify the failing traces.

Qwen2-Audio uses an29v3 for the native V2 runner and ac29 for Jittor V1.
Use the 16 kHz Swift setting SAMPLING_RATE=16000 and the pinned
weather-https.wav. Keep the preflight metadata next to each Step directory.
Run request.py with the corresponding audio-input29 reference from the
offload tool, before allocation. The comparator verifies the 82-token
prompt metadata and waveform digest. These are offline input checks.
Use audio_review.py with the official source path and both Step paths to
check the original full-string assertion separately from the score comparison.

MiniCPM-V 2.5 uses mn29 for the native V2 runner and mc29 for the V1
candidate. Use the original local checkpoint and cat.png. Run worker.py
with --offline and then prompt_probe.py before requesting a GPU. Record
both outputs in the side-specific check log. The comparator checks all
19 prompt IDs, the five-slice digest and the recorded engine settings.
Use mini_review.py to verify each decoded response against the unmodified
string in the pinned test module.
