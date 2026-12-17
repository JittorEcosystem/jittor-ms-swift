# Group A GPTQ: full-stage observer failure and root cause

266615.0: qh13,oneRTX4090,11m37s,FAILED1:0.All61raw files/9627313bytes independently passed size/SHA checks.Both original and repeated whole vectors strictly reproduce the old9c9 SHA;the first38stage outputs were saved.The first error is the second-call hook-count assertion,not a proven numerical failure or OOM.The failed result's zero full-call counter was only assigned on success;execution reached the assertion after two external calls.

The first saved arrays compared descriptively against Native264168.0 match at embedding/block0 and first differ atblock1:733FP16 elements,max absolute error0.001953125.Repeated stage fidelity is incomplete,so this remains a diagnostic lead without L2/L4 or completed-diagnostic credit.

A tiny Qwen2 CPU reproducer confirms that defaultauto_graph_replay=1 produces three Python traces for two external inference calls;controlledauto0 produces two.The corrected observer keeps default1,distinguishes external calls and actual traces,and retains/byte-checks every trace.All three trace arrays match,zero fallback.The Mac-only probe uses publicuse_blas=0 to avoid an existing Clang/OpenMP build limitation;it is not original GPU or official CPU acceptance.

The GPU retry keeps defaultauto_graph_replay1,model,inputs,float16,SDPA,strict whole-vector gate and comparison standards.Only the task observer changes;production mathematics and this failed record remain untouched.Counts stay GPU43complete/65remaining,CPU14of22complete.[Raw and controlled evidence](a-gptq-full-stages-266615-terminal-20261215.json).
