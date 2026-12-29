# Qwen2-Audio input check

Use audio29g for the native run and audio29h for the candidate. Run from the corresponding directory with the project offline environment, local model and weather-https.wav. Keep SIDE set to native or candidate. Hide GPUs for the two input checks.

1. With SAMPLING_RATE unset, run ../audio-input29/inspect_input.py and keep the reference JSON under ../audio-input29/.
2. Export SAMPLING_RATE=16000 and SWIFT_AUDIO_LOAD_BACKEND=librosa for request.py and worker.py. Compare the normalized waveform, mask and expanded tokens before allocation.
3. Run worker.py only inside a single GPU allocation. Keep VLLM_WEIGHT_OFFLOADING_DISABLE_UVA=1. CPU weight budgets are 9 GiB for the native run and 13 GiB for the candidate. This is an adapted configuration.

The test uses the upstream ff512877 assertion. Passing this check does not establish numerical alignment.
