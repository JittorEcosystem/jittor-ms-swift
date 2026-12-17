# A 组 arange CUDA 组件验收与源码发布

266440.0 在 qh04 使用1张 RTX4090，COMPLETED 0:0，Step10分45秒。87项 CUDA 工厂回归全部通过，零跳过、零错误、fallback0。8份原件共118162字节已独立校验大小与SHA；GPU UUID和实际加载ELF SHA见机器证据。复用 Native265729.0 的32项真实CUDA契约通过，以及 Mac118项独立CPU组件回归，不重复运行。

源码已发布至 [06e77be](https://github.com/King-Wood-Shen/jittor/commit/06e77be291177e768a2667e46e8402e530f9c6ae) 的 `support-unit-a-arange-default-20261215` 分支，未合入源码main。布局及中英文文档治理通过；结构门禁1545通过、16失败、23跳过，16个失败节点在同环境未加补丁基线全部重现，补丁随后逐字节恢复。保留基线与平台问题，不宣称整仓门禁通过。

旧265697.0运行器失败保持原记录；本次只修Pytest hook参数名后补缺失CUDA。原GPTQ模型L2/L4仍未通过，A组官方计数维持GPU43完整/65剩余、CPU14/22完整。下一步只补真实Candidate block0缺失的最终状态证据，复用Native264143.0；大磁盘SFT保留18GiB门槛后置。[机器证据](a-arange-cuda-component-terminal-266440-20261215.json)。
