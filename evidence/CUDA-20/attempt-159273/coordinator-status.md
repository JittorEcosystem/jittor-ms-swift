# CUDA-20 streaming logprobs GDB run

Job 159273 completed with exit 0:0 on one RTX 4090. The locally configured pinned Swift test `tests/deploy/test_logprobs.py::test_pt` reported 1 passed. Adapter lora1 returned 2 scored non-streaming tokens and 11 streaming scores with 55 top-logprob entries and final usage of 11. The runtime reported zero backend fallback.

The same source candidate previously failed. This run did not hit the empty-output assertion, a C++ throw, or the targeted output-edge deletion. The intermittent issue remains open. The observed pass applies to this run.

Original SHA256 values: pytest stdout `e1531a4e2f99f253302dfa841bd2857aa11d2bdfc9dc5646144672b42a318be1`, GDB `ff56d41c415185d23714636b9df1ce51d19404a88fa2a4e0749da90785324607`, Slurm `17b8a23de057724fe249dda02b2f6722c93b1fb2f82651ef8b4881fe827633ce`.
