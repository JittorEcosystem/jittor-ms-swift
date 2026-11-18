# Downstream Adapter CUDA activation regression

This bundle contains the downstream Adapter test that ran in bounded step
`188171.131`. It is not an unchanged upstream Swift test. The test file is
byte-identical to that run (SHA256
`d95cda0f268c6fca50436f80a69d1ecc053af4ad563d3e22b60d0b23567faf58`).
The portable worker and source identity check were revalidated on CUDA in
`188171.142`: eight runs of the same node, eight passing JUnit suites, no
skips or backend fallbacks, and 188 verified raw evidence files. The step
completed with exit code 0. This is bounded downstream coverage only.

The only test data embedded in code is a fixed eight-token input. Bring the
model and historical 96-array NPZ yourself. They are not part of this bundle.
The worker checks their SHA256 before importing Jittor.

Run only inside a one-GPU Slurm child step. Set these environment variables
to existing local paths:

- `ADAPTER_CANDIDATE`: executable Python environment with Jittor, compat,
  Swift and the tested core source.
- `ADAPTER_MODEL`: Qwen2-0.5B model directory.
- `ADAPTER_OLD_ARRAYS`: historical adapter array NPZ.
- `ADAPTER_OUTPUT_ROOT`: absent output directory.
- `ADAPTER_CACHE_ROOT`: absent, exclusive full JITTOR_HOME parent.
- `ADAPTER_NVCC_PATH`: executable CUDA compiler.
- `ADAPTER_PYTHON_CONFIG_PATH`: executable Python config helper.
- `ADAPTER_EXPECTED_JIT_KEY`: exact relative effective Jittor key for the
  pinned source and runtime; the runner rejects a different generated core.

Invoke `bash run_activation_cuda.sh`. The runner performs the single public
downstream node eight times, preserving separate save/reload processes,
`atol=rtol=1e-5`, CUDA parameter placement and fallback checks. It reserves
300 seconds in the step for raw evidence. A cold JIT rebuild may need one
fresh bootstrap process after the exact Jittor exit-3 marker.

The pinned Swift source lock is metadata, not a copy of weights or private
data. Package versions are in `compatibility.json`; Jittor and compat
provenance is also checked by the worker. No host-specific runner, JIT cache,
model, adapter NPZ, raw Slurm receipt or status document is shipped here.

## Evidence and scope

The exact historical public node was `tests/test_adapter_tuner_cuda_integration.py::test_qwen2_adapter_activation_and_saved_state_reuse`. The tested command is `bash run_activation_cuda.sh` inside an exclusive one-GPU Slurm step after setting the variables above. For the 2026-11-18 run, see [`188171.142`](../../../docs/cuda-evidence/adapter-mro67-188171-142.md); its command and raw log hashes are preserved in the terminal receipt SHA256 `3f9db1e19511088c9a575e49b657e4045fd21430bc60880b153b19fc52b47677`. This portable bundle excludes model weights, private historical arrays, local paths, and raw caches.
