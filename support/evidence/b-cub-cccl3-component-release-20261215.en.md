# CUB CCCL3 compatibility and release limits

Core [PR12](https://github.com/King-Wood-Shen/jittor/pull/12) merged into cuda at `acec05fbd63fe5e6d2a723741aae4e925aed6ae5`, tree `fad68450cfc2b620c7978882d1ec2c387ee9fea5`; all three files match readback. Supported Thrust iterators replace APIs removed in CUDA13/CCCL3, preserving stable DeviceSelect, nonzero flags, ordering, counts and index dtype.

Step265477.0, qh04, oneRTX4090: original CUB class8passed/0skips, six inherited cases including documentation and two added regressions. Coverage includes original bool[1,1320], empty/full/rectangular masks, int32/int64 and NaN/Inf/signedzero. Runtime tree353a636f77ef02ac0bd8a10b1261848c8950937e, core3ab3496489fdc2a90bcb19ea1cdc8ca495d8cf4413ff12f09cd187a7a494a23e.

Final normal CPU core: Native98passed/44skipped/1xfailed, Torch230passed/1accelerator skip; all374collected accounted,exit0. Layout/structure1588passed/6skips. Skips grant no computational pass. Offline CUDA13/C++17 and CUDA12.2/C++14 and C++17 compilation pass; CUDA12 execution is not claimed. Normal wheel/sdist builds,audits,default baseline comparison pass; all1178member paths remain identical,only kernel/RECORD contents change. Final tree differs from GPU source only in the reviewed package baseline.

Same-Step private eager full-model diagnostic crosses the compile failure and completes both original full generations,observer/common-prefix controls and541GPUparameter checks. All12 original .01/.01 logit vectors nevertheless fail:116056/384240outside,maxabs0.25. Retain terminalFAILED2:0 and successful archive. Native254242.1 reference is stored post-forward last-position logits,not a newly captured Native consumer boundary. Private eager controls do not certify the official default route.

[Structured evidence](b-cub-cccl3-component-release-20261215.json) records gates,devices and digests. Bounded CUB compatibility/release only,no official-level,complete-node,default-install,stock-baseline orL4promotion. B131 and full-model numerical acceptance for test_internvl2_phi3 remain open.
