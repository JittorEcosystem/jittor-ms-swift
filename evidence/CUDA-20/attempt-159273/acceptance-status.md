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
