# CUDA-20 server-side handoff

Updated: 2026-11-08 (Asia/Shanghai)

## 2026-11-08 root-pin fix and two clean passes

- Root cause is now identified: `Executor::run_sync()` receives raw `Var*` roots assembled from a `VarHolder`; before it acquires plan holds, `async_exec_wait()` / entry waits can release the GIL. Another Python thread can rebind the holder and release the last owner. At the mismatch snapshot (step `161535.27`), the one root/BFS/held address was still the same pointer and node id, but its Var flag was already clear. This explains why the planner observed one op and zero vars: the root's lifetime was not protected across the wait.
- Fix: pin the incoming roots with temporary `VarPtr`s before either wait; pin any dynamic roots appended during resolution; keep these pins until `build_exec_plan()` has acquired its batch holds, then drop the temporary pins. No graph mutation lock is held through fusion, compile, or execution. The six-file candidate is otherwise unchanged.
- Clean run `.29` and hot-cache repeat `.30` both completed on `cscg-qh08`, job `161535`, one RTX 4090 GPU, with the exact same source and compiled core. Both ran pinned Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`, frozen official `tests/deploy/test_logprobs.py::test_pt` (SHA-256 `83bdb395a9dfe64b6cd4c54beb1c12bb5896f3d4a9541d235e25f22a5acf4c93`), and passed with pytest exit 0. `.29`: 2 non-stream and 11 stream logprob tokens, 55 top-logprob entries, final usage 11, fallback delta 0. `.30`: 11 streamed logprob tokens aligned with final usage 11, fallback delta 0. Both used core SHA-256 `47fb10607ecada4fb726ed8c465e29ab2495a98713ec2693cd817fadc6248ab3`.
- Source identity: `executor.cc` SHA-256 `de563465d40e8fadd74b41e31414326c9e35d13acaada3b5292491c8cea08989`; `exec_plan.cc` `b29ea807c6cb95e9169ad0af737af9ef2bef7ac8e4a70b20c8be8367fa367bab`; `exec_plan.h` `4fc0c6c7b9070ce50bd3c03f396c593ed20d12015807b40383febc266260c0b7`; `fused_op.cc` `9d48d06b20744593b1f5713d6ca1c0fea1aad23c927d3b0279a8c539be42555e`; `node.cc` `87d9aac8e6732f5bc7ee075a5fa814a26afb527e1035623187f4d37c977552e8`; `node.h` `1c6477b2719d8a44ed6f706109dd357ac043138e25ad318808810326b0480d07`. Runner SHA-256 `8893fe8e55c2f3f031fddd58ac682102d7aa553e7de074a27a131d3eb4a98df4`. Archive manifests for both runs verify cleanly.

- Hash correction note (2026-11-08): the first HANDOFF entry omitted one `4` in the `executor.cc` SHA-256 (`...add74b1e...`, 63 hex chars). Both clean-run `runtime.txt` files and the delivered file verify the correct 64-character value `de563465d40e8fadd74b41e31414326c9e35d13acaada3b5292491c8cea08989`. The corrected value is now recorded above; the original source run logs are unchanged.

- Full logs, receipts, runtime identity, compiled-core digest, and per-file manifests are preserved in `attempt-step-161535-29-root-pin-clean-pass/` and `attempt-step-161535-30-root-pin-clean-repeat/`. Earlier failures (`.19`, `.22`) and intermittent pre-fix evidence remain preserved and are not erased. Two consecutive same-cache passes support accepting this bounded CUDA-20 regression; they do not establish a general stress-test guarantee.
- Next delivery: The six source files were delivered to personal `King-Wood-Shen/jittor` branch `cuda` by a normal fast-forward ref update with expected old SHA `2f9748591403f8a740b358d3c3b0a8a998e720bf`; remote commit `ac3517c906de348f3ac84cf118121c187346b087` preserves that CUDA-17 commit as a first parent. GitHub compare reports ahead 2 / behind 0 and exactly these six source files. The update used no force. Status/evidence are staged independently at `status-staging-20261108/` for the `JittorEcosystem/jittor-ms-swift` main owner; the shared main worktree was not edited or pushed.

## 2026-11-08 clean-candidate reruns

- Step `161087.213` is the clean six-file candidate run without source tracing. It failed reproducibly in the streamed request: non-stream HTTP 200, then server SIGSEGV at `0x191`; pytest reported an incomplete streamed response after 460.02 s. See `test-run-lifetime-handoff-v5/attempt-step-161087-213-clean-sixfile-fail/`.
- Step `161087.216` reused the exact source files and compiled core from `.213`. The frozen `tests/deploy/test_logprobs.py::test_pt` passed: non-stream and stream HTTP 200, 11 streamed logprob tokens aligned with usage, fallback delta 0. No source tracing was enabled. GDB attached after the server started but did not capture SIGSEGV; it observed normal service shutdown, then its post-continue `$_siginfo.si_signo` command errored because no signal context remained. The test receipt is a valid pass; the GDB capture is not valid fault evidence.
- Step `161535.19` repeats the same clean source and same `.213` JIT cache, without GDB. The non-stream request passed. The streamed request hit `executor.cc:665`, `batch_hold.size() == plan.all_vars.size()`, and the server did not close the pending response. The official test was still blocked at the 15-minute pool limit; Slurm ended the step with exit 143. The partial pytest and runtime logs are archived under `attempt-step-161535-19-clean-sixfile-timeout/`.
- The result is nondeterministic across clean runs (one stream SIGSEGV, one complete pass, one stream invariant failure). The exception-unwind probe still passes, but does not validate concurrent/stream execution lifetime. The six-file candidate is **not accepted** and must not be pushed to the personal branch. No runtime code was pushed.
- Step `161087.216` raw pass evidence and checksum manifest: `attempt-step-161087-216-clean-sixfile-pass/`. Step `161535.19` timeout/invariant evidence and manifest: `attempt-step-161535-19-clean-sixfile-timeout/`. Both outcomes are archived locally; the CUDA-20 child steps are terminal and no step remains active.
- Step `161535.22` used an isolated source worktree with a failure-only hold/plan pointer snapshot and a fresh core build. It failed streaming after 395.14 s with an unmapped fault PC `0x00007fe83807f7c0`; the crash reporter stack was in `jit_utils_core` signal handling. The hold-mismatch snapshot did not fire. See `attempt-step-161535-22-hold-mismatch-segv/`.
- Step `161535.23` reused that diagnostic source and cache with a GDB SIGSEGV catchpoint. The HTTP test passed (11 stream tokens, fallback delta 0), so the catchpoint did not fire; GDB then observed normal shutdown and exited 255 after the inferior was gone. No first-fault stack was captured. See `attempt-step-161535-23-firstfault-pass/`.
- Steps `.20` and `.21` are pre-test source/path gate failures and are separately archived; neither ran an HTTP request. The isolated diagnostic worktree contains the six candidate source changes, an added failure-only snapshot in `executor.cc`, and the exact `exec_runner.cc` bytes from the fixed checkout. It is task-local and uncommitted.
- Across the latest five clean or narrowly diagnostic runs, outcomes still vary: clean SIGSEGV (`.213`), clean pass (`.216`), clean plan-hold assertion timeout (`.19`), diagnostic SIGSEGV at an unmapped PC (`.22`), and diagnostic pass (`.23`). The hold-count assertion and invalid control-flow/destructor target appear in different failing runs; neither is yet traced to the preceding write or free. The lifecycle-handoff candidate remains **not accepted**; no runtime code was pushed to the personal branch.
- Failure-only runner: `run-hold-mismatch-diagnostic-step.sh`, SHA-256 `a91d60a9d1e249854cb1572b2a2df5091cde7de86392bc9ce753694baaf80775`. First-fault runner: `run-hold-mismatch-firstfault-step.sh`, SHA-256 `acc7e3be17cf4e464c25b6d97dca4a6d0e3eb9d3a0d02a77325954e2777d7768`.

## Latest CUDA-20 diagnostics (steps 161535.11–.13)

- Step `.11` added plan/hold object identity logs on a fresh HTTP run. It reproduced generation 177 / stamp 320 with `bfs_nodes=1`, one held entry, `plan_ops=1`, and `plan.all_vars=0`; plan, state, hold-vector, BFS-vector, and backing-buffer addresses all remained stable. The apparent second thread entered generation 178 only after `.11`'s failed state had been recycled, so this was sequential pool reuse, not concurrent use of one `BatchState`. The 15-minute step limit expired while the streaming HTTP client waited for an incomplete response.
- Step `.12` failed to load the newly instrumented source because the runner reused `.11`'s JIT build cache. Its log is archived as a cache-gate failure and is excluded from root-cause conclusions.
- Step `.13` cold-built `jittor_core` under a unique cache root and loaded the diagnostic source. Non-stream returned 2 scored tokens. At generation 404 / stamp 702, the plan again had one BFS node and one hold but zero vars and one op. The held address `0x7fbdf33e7440` was reported as node id 6780 with `is_var=0`; the `run_sync` entry guard did not report a non-Var root. This narrows the issue to a Var becoming an Op or being freed/reused after `run_sync` entry, but does not distinguish those possibilities. The same step hit the 15-minute limit before the streamed HTTP response or pytest receipt completed.
- Raw archives and hashes are under `test-run-lifetime-handoff-v5/attempt-step-161535-11/`, `attempt-step-161535-12-stale-cache/`, and `attempt-step-161535-13-cold-cache/`; `.13/diagnosis.md` records its exact evidence and interpretation.
- The local `cuda25-fa124` worktree was restored to its original six modified files with their recorded SHA-256 values; no diagnostic-only changes remain there.

Next: add run-entry root snapshots and mismatch-time liveness/free-queue fields, plus a gate that verifies the unique marker exists in and the loaded `jittor_core` resolves from the expected cache. Then rerun the frozen HTTP regression with the existing 1-GPU/15-minute limit. Do not publish runtime changes until the regression passes.

## Stop state

- Latest CUDA-20 child step: `161087.175`, owner `cuda20-lifetime-handoff-v5`, node `cscg-qh09`, terminal `FAILED`, exit 1, elapsed about 00:00:56 wall clock. Step 175 was a first-chance GDB diagnostic on the same source/cache/test: non-stream passed, then stream SIGSEGV'd before any scored token; GDB caught the first signal.
- No CUDA-20 child step remains active; CUDA-20's GPU and cold-JIT leases were released. The shared parent allocation `161087` remains owned by another task and was not changed.
- Step 128's runner-only failure is superseded: that step never started HTTP due to a whitespace-sensitive hold-count grep; step 142 fixed that runner issue and reached the official test.

## Confirmed diagnosis and exception evidence

The v4 stream failure was a server-side SIGSEGV, not an independent HTTP framing fault. Offline symbolization located the fault in `jittor::count_fuse` at an indirect virtual call through `ops[i]` to `requested_backend()`. The call chain includes `build_exec_plan`, `Executor::run_sync`, and `sync_all`. A stale or corrupted `Op*` while building the plan is the leading hypothesis, not proven reclamation: there is no core dump or captured op identity.

The v5 step-128/142 probe built a small lazy tensor graph, injected an exception after BFS acquired holds, caught it, and successfully synchronized the same graph afterward. The probe reports holds acquired and returned to zero, then successful reuse of the graph. This validates only the exception cleanup path for that probe. Step 142's official HTTP test then failed: non-streaming HTTP 200; streaming HTTP 200 headers followed by server SIGSEGV before any scored token. At stamp 320, the plan trace was non-empty and had producer/enqueue audits (`ops=2`, `vars=2`, `op_outputs=2`, audits=2 each). Step 142 fault PC `0x00007fd565ad1130` was unmapped. Step 175 GDB captured the first SIGSEGV at PC `0x191`, `Node::release_both_liveness()+579`, during deferred Node destruction in `recycle_batch_state`; r14 candidate object `0x7f249f345a60`, invalid destructor target in rax=`0x191`. This establishes a Node/free-buffer corruption path at batch cleanup but not the object identity or the earlier overwrite/reclamation. The lifecycle-handoff candidate is not accepted.

## Checkouts and uncommitted changes

Local source worktree:

- Absolute path: `/Users/xinshen/Desktop/master2/清华/jittor/jittor-lab/worktrees/cuda25-fa124`
- Branch: `publish/cuda20-on-personal`
- HEAD: `9b0e21ac86e7ace1c7c9342b9e0f09f69f190701`
- Six modified source files: `src/core/exec_plan.cc`, `src/core/exec_plan.h`, `src/core/executor.cc`, `src/core/fused_op.cc`, `src/core/node.cc`, `src/core/node.h`.
- Local six-file diff SHA-256: `76c8d3026548238f7436446dbda8fd078c97bd89db2c736c0ad0093286c15efa`.
- Local modified-file SHA-256 values:
  - `exec_plan.cc`: `b29ea807c6cb95e9169ad0af737af9ef2bef7ac8e4a70b20c8be8367fa367bab`
  - `exec_plan.h`: `4fc0c6c7b9070ce50bd3c03f396c593ed20d12015807b40383febc266260c0b7`
  - `executor.cc`: `5c116ef8463f96d4bc5a8a0808ea53d171b294057aac601abd397e3ec30e8bba`
  - `fused_op.cc`: `9d48d06b20744593b1f5713d6ca1c0fea1aad23c927d3b0279a8c539be42555e`
  - `node.cc`: `87d9aac8e6732f5bc7ee075a5fa814a26afb527e1035623187f4d37c977552e8`
  - `node.h`: `1c6477b2719d8a44ed6f706109dd357ac043138e25ad318808810326b0480d07`
- Local runner: `artifacts/cuda-adaptation-board/evidence/CUDA-20/run-lifetime-handoff-v5-step.sh`, SHA-256 `d4d27ffef04bc7da64d99fedc3a36bf802a8467b933ba261c447b6fcc4f591b8`.
- Local exception probe: `artifacts/cuda-adaptation-board/evidence/CUDA-20/plan-hold-unwind-check.py`, SHA-256 `715b5235563cefef3ca22af3a1a3037c4363bce50fb9bd121f93a66bd94c6d41`.
- `g++ -std=c++17 -fsyntax-only` passed for the changed core translation units and `test_exec_plan_properties.cc`; `git diff --check`, Bash syntax, and exception-probe Python syntax also passed. Only existing unqualified `std::move` warnings appeared.

Remote source-audit checkout:

- Absolute path: `/home/xinshen/_state/jittor-ms-swift-cuda-20261102/source-audit/CUDA-20/jittor-plan-lifetime`
- Branch: `cuda20-plan-lifetime`
- HEAD: `fa124604ffbca11ec2236b647d0725621d5b1298`
- Seven modified files: the six above plus `src/core/exec_runner.cc`.
- Remote seven-file diff SHA-256: `d6033cd0c5410a5954e58c3c955dd087a549b20354c878da8b57a64ddbb15d80`.
- The remote diff is **not byte-identical** to the local diff: it also has `exec_runner.cc`, and its `fused_op.cc`/`exec_plan.h` edits are larger. Reconcile the two working copies before any push or overwrite; neither is committed.
- The pre-v5 remote source backup is `/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-20/source-backups/lifetime-handoff-v5-preimage/`.
- Remote v5 runner is `/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-20/run-lifetime-handoff-v5-step.sh`, SHA-256 `d4d27ffef04bc7da64d99fedc3a36bf802a8467b933ba261c447b6fcc4f591b8`.
- Remote exception probe is `/home/xinshen/_state/jittor-ms-swift-cuda-20261102/source-audit/CUDA-20/test-acceptance/plan-hold-unwind-check.py`.
- Step-128 logs are archived locally at `/Users/xinshen/Desktop/master2/清华/jittor/artifacts/cuda-adaptation-board/evidence/CUDA-20/test-run-lifetime-handoff-v5/attempt-step-128-runner-check/`; remote run directory is `/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-20/runs/lifetime-handoff-v5-161087-128/`.

## Latest raw failure archive

- Step 142: `test-run-lifetime-handoff-v5/attempt-step-142/` (official HTTP failure before first streamed score).
- Step 175: `test-run-lifetime-handoff-v5/attempt-step-175-firstfault/` (first-chance SIGSEGV capture, all-thread stack, registers, GDB process mappings, pre-attach server maps, pytest/JUnit, receipts, hashes).
- Step 175 returned pytest exit 1 after 47.63 s; pool registration is terminal `FAILED`, and CUDA-20 has no remaining GPU/JIT lease. The GDB exit 255 follows the scripted redelivery of the captured SIGSEGV.

## Model and test configuration

- Official test target: Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`, `tests/deploy/test_logprobs.py::test_pt`, Transformers backend.
- Existing tiny Llama model and checkpoint-3 LoRA adapter are injected by the task-local runner; the v4 receipt reported RTX 4090, CUDA enabled, fallback delta 0. The runner caps the context at 128 tokens; the observed prompt had 117 tokens and Swift reduced max generation to 11.
- The test is a real local HTTP serving request. v4's non-streaming request completed; the stream failed when the server segfaulted.

## Previous next-action note (superseded)

The investigation action above was written before root-pin steps `.29` and `.30`. The root identity evidence and two clean official HTTP passes now supersede the earlier unresolved hypothesis. Preserve the earlier failures as historical evidence; follow the root-pin delivery instructions in the section at the top.

## Authorization and constraints

- The user explicitly approved the v4 symbolized fix route: acquire graph snapshot/plan holds before fusion, hand the batch holds into execution without a gap, and do not hold the graph mutation lock through `count_fuse`, compile, or execution. The user also approved a bounded single-GPU official regression on the existing pool and an exception-unwind check.
- The server-side migration was canceled by direct user instruction; desktop Codex is the active owner again. The existing bounded regression authorization was used for steps 142 and 175 (the latter a first-chance GDB diagnostic). Do not treat the exception probe or local syntax checks as acceptance, and do not change the shared parent allocation.
- Earlier automatic review rejected sending task-local absolute paths and experiment scope to another thread. Do not retry that message or route around the rejection. Local handoff documentation is authorized; the sanitized status was updated in `JittorEcosystem/jittor-ms-swift` `main` at commit `b99aca97a722b37f5dc459cd67db931ea544efda`; source code was not pushed.
