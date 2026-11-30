# ReFT training on one RTX 4090

The runner uses the pinned MS-Swift ReFT script, the Qwen2.5-7B-Instruct
checkpoint and the `swift/self-cognition` JSONL. Provide a local copy of
each asset. All output, including the generated rotation fixture, belongs
outside the repository.

Use independent native PyTorch and CUDA Jittor environments. Set the
absolute interpreter and dependency paths with `REFT_NATIVE_PYTHON`,
`REFT_NATIVE_PYTHONPATH`, `REFT_JITTOR_PYTHON`, and
`REFT_JITTOR_PYTHONPATH`. Include PyReFT 0.0.7 and PyVene 0.1.8 in both
environments. The candidate uses Jittor and compat 2.0.2 built from
`4b92e2e735942dc234b80c2c058a1092a4bfe7fb` with the
[published task patch](../../docs/cuda-evidence/reft-201194/jittor.patch)
and CUDA 13. Use the downstream lock for the candidate's Python dependencies.
Configure the CUDA toolkit and Jittor build cache for that environment
before running.

```bash
tools/task_reft_cuda/run.sh fixture "$SWIFT_SOURCE" "$MODEL_DIR" "$DATA_JSONL" "$RESULTS"
tools/task_reft_cuda/run.sh epoch "$SWIFT_SOURCE" "$MODEL_DIR" "$DATA_JSONL" "$RESULTS"
tools/task_reft_cuda/run.sh resume "$SWIFT_SOURCE" "$MODEL_DIR" "$DATA_JSONL" "$RESULTS"
```

The fixture phase exports the native initial rotation and intervention
weights. Set `T04_REFT_NATIVE_ROTATION_FIXTURE` to reuse a previously generated
fixture. The epoch phase compares 1,000 paired microbatches and reloads the
Jittor adapter in a fresh process. The resume phase saves step 1 of an
uninterrupted two-update run, then loads it in a separate process with the
same two-update schedule. Both phases run native PyTorch first. The runner
uses eager attention, the official Qwen template, and serial data loading.
