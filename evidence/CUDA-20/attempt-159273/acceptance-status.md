# CUDA-20 official streaming regression status: Slurm 159273

Updated: 2026-11-06

## Test result

The frozen official Swift node `tests/deploy/test_logprobs.py::test_pt` passed once in Slurm job 159273: 1 passed in 78.84 s. The run used one RTX 4090, completed in 1:29 under a 15-minute limit, and exited 0.

Both HTTP paths completed for adapter `lora1`: non-streaming returned 2 scored tokens; streaming returned 11 scored tokens and 55 top-logprob entries, matching final completion usage of 11. One final text-only flush chunk had no token delta and no logprob entries. Runtime reported CUDA enabled and fallback delta 0.

## Runtime identity

- Swift: `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`
- Jittor core: `fa124604ffbca11ec2236b647d0725621d5b1298`
- Jittor compat: `f82913e38fbf0487e64a898449a75e1021e520c4`
- Runner: `8f092811a8a6e66569dcde96fd435bd752062c104877ebf01ebdb9d1c4276b05`

## Interpretation

The same pinned candidate had failed earlier with the empty-output invariant. In this GDB run, the assertion did not recur, GDB recorded no C++ throw, and the selected `erase_output` condition did not hit. Three batch-stamp-320 Ops were freed with one output and destroyed with zero outputs on one worker thread, but no matching edge removal was captured. Thus this is a valid passing test run but does not prove the intermittent lifetime/concurrency failure is fixed or identify its cause.

No source code was changed in this run. The unvalidated local bounded edge-ring diagnostic remains local and was not part of the tested candidate. No new fix was pushed to the personal CUDA branch.

## Raw local evidence

The CUDA adaptation board retains the original evidence in `artifacts/cuda-adaptation-board/evidence/CUDA-20/test-run-159273/`.

| File | SHA-256 |
|---|---|
| `diagnosis.md` | `f863d616bd6ff1670fdf7b2ec788faf73682c7a250caac790957dd20e4073baa` |
| `test-receipt.json` | `fe1f60734098bd48a033b07f6da6dbfceab164238a1d30ea7bd5fc6cd23a234a` |
| `test-receipt.junit.xml` | `18860d8beb55e118ae65f73bccc50925c9f6ddc73a1201eb604c4312e6bbac77` |
| `gdb.log` | `ff56d41c415185d23714636b9df1ce51d19404a88fa2a4e0749da90785324607` |
| `pytest.stdout.log` | `e1531a4e2f99f253302dfa841bd2857aa11d2bdfc9dc5646144672b42a318be1` |
| `pytest.stderr.log` | `3bbba55767270e6c0ad448cd72166a93d4631ed2aeae45deed0196d3b8bd7165` |
| `runtime.txt` | `1e9287440ef2e8995056d8614b461b55bcd2c4806c4bc03166999b530a2b3601` |
| `server-runtime.json` | `c47e6dc9e67c67a8a6be8ba033bb4f4b1eb971bae09e61d956832a5c5dda433d` |

## Follow-up diagnostic preparation

After reviewing `Node::free()`, the local trace now records each output edge identity immediately before `Node::free()` clears an Op's `_outputs` vector. It also records ordinary final `erase_output` events and filters both paths to batch stamp 320. Failure reporting matches both Op address and Op ID to reduce false matches if an address is reused.

Local static checks passed: `git diff --check`, `bash -n` for the bounded batch script, and C++ `-fsyntax-only` for `node.cc`, `exec_plan.cc`, and `fused_op.cc`. The compiler emitted existing style/VLA-extension warnings. No full core build, CUDA run, or upload has occurred for this expanded diagnostic. It remains unvalidated and has not been pushed as a fix.

Local diagnostic input hashes:

- `exec_plan.cc`: `041e35b9574da04fddfdc3e5871582736992edae0b254be94f0030a904759427`
- `exec_plan.h`: `edacdd0678f6db21ae871cb356a703ac6dda71e3d34965cc0238cf10bfe01ab0`
- `fused_op.cc`: `b17d1df35f2441a70a36a43e00adab4ead453c2046c21e2dd97c2af70f83df13`
- `node.cc`: `375f710d3cd92855a1b376f08e3fbf1384d1d255dcc8d2315aef4e380bb2d683`
- `node.h`: `1b8f2c7d0e7e53fc414cd9056d32beabce04921570f600902797d1158d66878a`
- `run-strong-test.sbatch`: `ef6c458a414e4efbda88c3fa79932821ac7e0fa0f12b188617c052cf1a1eb147`
