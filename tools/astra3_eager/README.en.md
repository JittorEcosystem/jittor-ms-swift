# Single-GPU Qwen2 deployment validation

Use only in an isolated Jittor CUDA job. No global hook is registered. Preserve the official tests, inputs, weights, sampling settings and assertions. This profile covers eager execution only. It cannot establish support for the default compiler mode.

1. Export swift and tests at ff512877 into a private directory. For deployment dataset cases only, run `patch -p4 < /path/to/dataset.patch` in that export. The patch requires Python 3.10 or later. It accepts keyword-only dataset provenance and preserves the wire payload.
2. In the isolated Jittor shim environment, set `JITTOR_TORCH_SHIM=1`. Point `ASTRA3_MODEL` at the verified Qwen2-7B-Instruct snapshot and `B_EVIDENCE` at a job-specific evidence directory.
3. Run `python prepare.py SOURCE_VLLM SCRATCH/vllm LAZY_CACHING_PY` with the pinned vLLM 0.29 package directory, a fresh destination and the existing caching.py compatibility file that defers GraphPickler imports. The script checks input hashes. Keep the shim first and put SCRATCH before the original vLLM distribution for the parent and its children.
4. Verify raw JUnit, numeric Slurm step, single-GPU visibility, model device and fallback counters for parent and worker. The worker file records parameters and device at first execution. It cannot establish request completion on its own. Check all 1,000 responses for the dataset cases.

### Offline child-process check

In 306568.0 the parent loaded the private vLLM package. The Jittor shim reordered PYTHONPATH for the API server launched by python -m, which picked up shared vLLM with eager disabled. In the private working directory only, link vllm to EAGER_ROOT/vllm. For the missing torch.torch_version import in FlashInfer in 306567.0, select the built-in sampler with VLLM_USE_FLASHINFER_SAMPLER=0. Preserve the requested sampling parameters. Output equivalence remains unverified.

Without visible GPUs, append the directory containing child.py to PYTHONPATH and run python -P -B /path/to/child.py with the job interpreter and working directory. This checks package resolution in both processes, sampler selection and API server import. It provides no GPU inference credit.
