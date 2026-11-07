# CUDA-20: LoRA HTTP serving

## Accepted configuration

- Downstream repository: `JittorEcosystem/jittor-ms-swift`, unified delivery branch `cuda/adaptation`.
- Tested task commit: `7dfe71988fe05b766082e1f692b9426b767b6194`.
- Upstream Swift: `4.5.2`, source commit `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`.
- Actual Jittor and compatibility candidate: `fa124604ffbca11ec2236b647d0725621d5b1298`.
- Runtime: CPython 3.11, CUDA 12.2.140, g++ 11.5.0, SM 89, NVIDIA GeForce RTX 4090.
- Model: CUDA-05 synthetic one-layer tiny Llama FP32; LoRA checkpoint-3, rank 4 on `q_proj` and `v_proj`.
- Entry: Swift `deploy_main`, official Transformers backend, Jittor Torch shim, OpenAI-compatible HTTP API and Swift `InferClient`.
- Slurm job `152355`: all six fixed requests completed through HTTP and matched direct LoRA text; adapter tensors were nonzero; every direct model parameter was on Jittor CUDA; fallback delta was zero; the maximum direct adapter/base next-token logit difference was `0.0024764537811279297`. Comparator status: `pass`.
- The service received SIGINT and shut down cleanly; Slurm state was `COMPLETED`, exit code `0:0`.

## Evidence and boundaries

Raw runtime reports are retained at `/Users/xinshen/Desktop/master2/清华/jittor/artifacts/cuda-adaptation-board/evidence/CUDA-20/attempt-152355/`. Their SHA-256 digests are recorded in `support/accepted-configurations.json`.

The six greedy response texts are identical because the tiny model stops early; the measured logits difference establishes that the nonzero loaded adapter changes the model distribution. This result covers only this tiny FP32 model, adapter, Transformers serving route and six requests. vLLM is not installed. The compatibility pin `0a23c2410cf3571e15200466b4caf4019f90d8cf` was not tested; the actual candidate was `fa124604ffbca11ec2236b647d0725621d5b1298`.


## Focused official regression run — Slurm 157912

The official node `tests/deploy/test_logprobs.py::test_pt` passed on one NVIDIA RTX 4090 (`cscg-qh17`): `1 passed in 258.51s`, exit code 0. The local tiny Llama and CUDA-05 adapter were injected through `DeployArguments`; one non-streaming and one streaming request both returned HTTP 200, and the fallback delta was 0. The tested Swift commit was `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`; the instrumented Jittor source commit was `04ba2550b364cae4ffe155321ca548bbcb3da6a4`, based on `fa124604ffbca11ec2236b647d0725621d5b1298`.

This run did not reproduce the intermittent empty-output failure from job 157866, so the root cause remains unresolved and this pass does not establish a fix. A sanitized receipt summary is retained in `support/evidence/CUDA-20/test-acceptance-157912/acceptance-summary.json`; raw run files remain outside this repository.


## Strengthened streaming logprobs regression — Slurm 158963

The focused official `tests/deploy/test_logprobs.py::test_pt` path was rerun with strict per-token logprob checks on one RTX 4090 (`cscg-qh04`). The non-streaming request passed with two scored tokens. The streaming request completed with HTTP 200 and returned 11 content tokens plus 55 finite top-logprob entries, but its final content token (`word8`, `finish_reason=length`) had `logprobs=None`; the strengthened assertion failed (`1 failed in 399.81s`, pytest exit 1). Runtime evidence reports CUDA active and fallback delta 0.

This is the latest regression result and it supersedes the earlier bounded pass for the stricter per-token streaming criterion. It does not confirm a root cause or a fix. A sanitized summary is retained in `support/evidence/CUDA-20/test-acceptance-158963/acceptance-summary.json`; raw logs and JUnit remain in the local evidence archive. The JUnit SHA-256 is `250d83cdcab2bffe0c72968fc8562f9e614ac5f400d25b8aeb7e20df76218630`.


## Lifecycle-handoff candidate regression — pool step 161087.142

The bounded one-GPU rerun of the lifecycle-handoff candidate failed (`exit 1, 00:07:48`). The exception-unwind probe passed and released its temporary holds; this is probe evidence only. In the official Swift HTTP test, the non-streaming request returned HTTP 200. The streaming request returned HTTP 200 headers, then the server terminated with SIGSEGV before any scored token (`stream_logprob_tokens=0`).

Immediately before the crash, the trace recorded a non-empty plan snapshot at stamp 320 (`ops=2, vars=2, op_outputs=2, producer_audits=2, enqueue_audits=2`). The reported fault PC (`0x00007fd565ad1130`) had no mapping; the captured stack contains only signal-handler frames and libc. The exact faulting object or code pointer is unresolved. Therefore the lifecycle-handoff candidate is not accepted as a fix, and no source code has been pushed. CUDA-20 released its child-step GPU/JIT leases; the shared parent allocation was left unchanged.

The next diagnostic is to archive the raw step logs and obtain the first-chance native stack plus process mappings or invalid object/code-pointer identity, then inspect for a concrete hold-coverage gap before another run. A read-only desktop SSH attempt could not resolve the task node hostname, so raw logs are not yet in the local evidence archive.


## First-chance GDB diagnosis — pool step 161087.175

A bounded diagnostic reran the exact lifecycle-handoff source, pinned official Swift test, and warm JIT cache on one GPU. The exception-unwind probe passed. The official test passed its non-streaming request with 2 scored tokens, then the streaming server crashed before producing any scored stream token; pytest failed after 47.63 seconds.

GDB attached to the task's own server process and captured the first SIGSEGV (SEGV_MAPERR) at PC 0x191. The native stack was Node::release_both_liveness()+579 -> recycle_batch_state -> Executor::run_sync -> sync_all. Disassembly shows a deferred Node destruction through an invalid virtual destructor target: register rax=0x191; candidate object address in r14=0x7f249f345a60. All-thread stacks, registers, and process mappings were archived locally. GDB exited 255 after the script recorded evidence and redelivered SIGSEGV to the server; this was the expected capture termination, not an attach failure.

This locates the observed failure in deferred Node destruction during batch-state cleanup. The exact Node identity and the earlier overwrite/reclamation event remain unresolved, so the lifecycle-handoff candidate is not accepted and no source code was pushed. The step-142 and step-175 raw records are archived in the local CUDA-20 evidence directory.


## Core availability note

The system generated a Python core for the step-175 server, but its file is owned by root with mode 0640. The task account cannot read it, and its journal permissions do not allow `coredumpctl` access. No privilege escalation or permission change was attempted. The first-chance GDB stacks, registers, and process mappings remain available in the local evidence archive.
