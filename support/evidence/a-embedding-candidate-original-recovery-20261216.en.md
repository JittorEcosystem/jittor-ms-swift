# Embedding Candidate runtime recovery

Native267216.0 already passed the original L1/L3 and is reused without rerunning. Both Candidate preflight failures remain explicit:268858.0,oneRTX4090 on qh09,failed1:0 because the read-only launcher called unavailable torch.cuda.init;v2 removes that call while retaining public set_device and realUUID verification.268911.0,oneRTX4090 on qh13,completed matching Jittor/Flash compilation,then actual denseBF16GQA backward reached the throwing at::sum_out placeholder in the old privateC9 runtime. Neither attempt entered original pytest training; neither is a task numerical failure or a pass.

The public cuda branch already implements bounded BF16/FP32 sum_out with shape,dtype,device and contiguity validation,FP32 accumulation,and native copy_into that preserves out storage/aliases. The recovery pins pristine public commit9896a644; no production patch is added and the legacy rebinding-only patch is not used.17,486files freeze the private execution environment and exact assets. This restores the required GQA backward operator without deleting backward or changing the original model,data,test or tolerance.

At this snapshot269015.0 runs on qh17/oneRTX4090,UUID GPU-03f24f7f-9514-c906-f455-97cd5021f68e. RealBF16Flash forward/backward must pass before the same allocation executes all original1745/17rows,batch4/accumulation4,437microsteps,110updates and22full checkpoint readbacks. Compilation and checkpoints stay on node scratch;durable evidence is capped at32MiB.

Both failure archives and all manifest-listed files were independently verified;see[machine-readable evidence](a-embedding-candidate-original-recovery-20261216.json). No new official pass,L2/L4,default-installation or whole-library credit. A counts remain43complete/65remaining.
