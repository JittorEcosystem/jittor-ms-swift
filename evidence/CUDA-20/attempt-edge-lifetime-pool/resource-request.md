# CUDA-20 edge-lifetime diagnostic prepared for shared pool

Updated: 2026-11-07 (Asia/Shanghai)

No Slurm job was submitted by CUDA-20. The 8+4 GPU shared pool is still pending; keep existing job 161047 unchanged. Once a pool allocation reaches `RUNNING`, use `pool.py run` for one exclusive step:

- GPUs: 1
- CPUs: 8
- Memory: 32 GiB
- Time: 00:15:00
- Node requirement: inherited from the running pool allocation
- Step owner: `cuda20-edge-lifetime`

Command on the gateway after the pool is `RUNNING`:

```bash
python3 /home/xinshen/_state/jittor-ms-swift-cuda-20261102/resource-pool/pool.py run \
  --owner cuda20-edge-lifetime --gpus 1 --cpus 8 --memory-gb 32 --time 00:15:00 -- \
  bash /home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-20/run-edge-lifetime-step.sh
```

The command intentionally omits `--job-id`, allowing the pool manager to choose a running allocation with capacity. The step script preserves the pool-provided GPU visibility and isolates its log directory and JIT cache using `SLURM_JOB_ID` plus `SLURM_STEP_ID`.

The following audit files are uploaded to the task-isolated CUDA-20 source copy and their SHA-256 values match the local inputs:

- `src/core/exec_plan.cc`: `041e35b9574da04fddfdc3e5871582736992edae0b254be94f0030a904759427`
- `src/core/exec_plan.h`: `edacdd0678f6db21ae871cb356a703ac6dda71e3d34965cc0238cf10bfe01ab0`
- `src/core/fused_op.cc`: `b17d1df35f2441a70a36a43e00adab4ead453c2046c21e2dd97c2af70f83df13`
- `src/core/node.cc`: `375f710d3cd92855a1b376f08e3fbf1384d1d255dcc8d2315aef4e380bb2d683`
- `src/core/node.h`: `1b8f2c7d0e7e53fc414cd9056d32beabce04921570f600902797d1158d66878a`
- `run-edge-lifetime-step.sh`: `08ea53ff81159ea8a420feb366dc7931153162278738a20e3191922fd933b061`

The expanded trace records both final `erase_output` events and the output edges cleared directly by `Node::free()`, filtered to batch stamp 320. It records the first planner enqueue path and reports matching records only on the empty-output invariant. C++ syntax-only checks, shell syntax check, and `git diff --check` pass locally; the remote CUDA build/test is pending pool availability.
