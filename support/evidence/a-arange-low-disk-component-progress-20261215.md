# A 组低磁盘 arange 组件验证

Home 可用4.8GiB，低于一步 SFT 完整归档所需18GiB；保留空间门槛，后置 SFT。当前验证无需模型下载与checkpoint的公共 arange dtype 修复，不计原 GPTQ 模型 L2 通过。

- 265729.0：qh06，1张RTX4090，16秒，COMPLETED 0:0；独立真实Torch的32项CUDA dtype/value合约全部通过、零跳过，未导入Jittor。
- Mac ARM64 CPU：同三份Python源码在含Mac ABI修复的基线验证，工厂88项与相邻dtype31项通过，有1项重合，共118个独立测试。原生Jittor arange仍为int32，公共Torch arange为int64，值相同，fallback为0；仅组件回归。
- 265697.0：qh04，1张RTX4090，冷编后因证据插件钩子参数名错误失败，测试执行0项，不计通过。仅修运行器参数名，服务器实际Pytest 7.4.4离线插件注册已过；生产源码不变。
- 266440：申请1张4090，当前快照PENDING/Priority，无实际Step或分配卡数；仅补87项缺失CUDA工厂回归，不重跑CPU。

原生Goal仍blocked，接口不支持resume；窗口已按用户要求继续执行，未伪造完成。官方计数仍为GPU43完整/65剩余、CPU14/22完整。源码发布等待Candidate CUDA结果。[机器证据](a-arange-low-disk-component-progress-20261215.json)。
