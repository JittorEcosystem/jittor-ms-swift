# Native L1/L3 acceptance for the unchanged embedding original

The independent Native `tests/train/test_embedding.py::test_embedding` completed on **267216.0, qh04, one RTX4090, COMPLETED0:0**, UUID`GPU-f54b1242-12ae-0c83-66b0-1c08461046ec`. Original pytest setup/call/teardown pass with zero skips. Swiftff512877,Torch2.11.0+cu130,Transformers4.56.2 and the private matched FlashAttention2.8.3 runtime preserve the original model,data and training arguments.

The entire1745training/17validation rows,batch4,accumulation4,one epoch,437microsteps and110updates execute. All22checkpoints5,10,...,110 receive full fileSHA and adapter/optimizer/scheduler/RNG readback. All392adapter states match the live model at each save; every392optimizer counters reach that checkpoint global_step, with parameter changes between checkpoints. Actual BF16/FlashAttention2 execution records34328varlen forwards,12236varlen backwards and616dense forwards. Logged losses/gradient norms are finite; the original final singleton microbatch and its zero gradient norm are retained.

There are35evidence files plus their manifest,19,751,173bytes total. The2,404,019-byte archive SHA256 is`5c479a51a775d7294f3860c6d68a34e9f97af856b0f7ff3184182081b08c5552`. Independent terminal audit verifies Slurm,device,JUnit,all receiptSHA,raw optimizer counter scalarSHA and training logs. Checkpoints total1,341,900,181bytes and were fully saved/read on private node scratch before successful cleanup; permanent raw retention is not claimed.

Step elapsed326seconds; recorded Torch peakallocated1,387,915,264bytes(1.293GiB),reserved1,455,423,488bytes(1.355GiB). These scheduling-only measurements include observation/readback overhead and grant no L4 baseline.

**Only the Native original L1/L3 pass. The Jittor original,L2 andL4 remain open; A stays43complete/65remaining.** Preserve the old Candidate251082.0 failed one-step diagnostic. This isolated runtime does not certify default installation or the whole library.

See[machine-readable evidence and file manifest](a-embedding-native-original-267216-20261216.json).
