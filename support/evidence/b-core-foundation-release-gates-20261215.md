# B 组核心修复发布门禁

Jittor 核心 [PR #11](https://github.com/King-Wood-Shen/jittor/pull/11) 已合并到 `cuda`，提交 `306c156731a322eb615ae4d14bf25deb701b2590`，tree `0b1cb9611b1b830f60a7677e7ea82219e942d517`。目标分支回读的 76 个变更文件与已验 head `f55630769b2ee0f04939fd5efbcb2f55eea89294` 完全一致。此记录只验收框架发布门禁，B131 责任范围及固定 Swift `ff512877` 保持不变。

| 门禁 | 已验证结果 | 适用范围 |
|---|---|---|
| 正常 Torch CPU smoke | 5,325 passed、2,309 skipped、0 unexplained skips；会话覆盖全部 7,634 collected，exit 0 | 最终 tree；源码运行前后不变。跳过不计计算通过。 |
| 原生 Jittor CPU smoke | 复用 4,592 passed、2,691 skipped、5 xfailed | tree `a83f3aa71b8f5bd24c32e08780e9097a129cee7a`；最终差异仅 Torch CLI 及两份 Torch 测试，未改变该阶段的计算。 |
| 必需布局及结构 | 1,588 passed、6 skipped | 最终 tree；原布局和结构入口。 |
| CLI、启动与别名定向回归 | 86 passed、0 skipped | 修复文件式 `torch.distributed.run` 导入后遗漏 registry 的问题；保留重复安装、模块身份及 `python -m` 检查。 |
| CUDA 核心及受影响契约 | Step `265251.0`，1 张 RTX 4090；原生 Jittor 131 passed、10 skipped、2 xfailed，Torch 231 passed；设备/卷积契约 69 passed、0 skipped | tree `a83...`，最终 CLI/测试差异未修改这些计算或设备路径。此处不是独立 PyTorch 整模型对拍。 |
| 发布包 | compat wheel/sdist 正常重建、内容审计通过，修改的运行文件字节均与源码一致；core 包按无变更内容证明复用 | 打包验证；不作为实际安装后的下游 CUDA 验收。 |

核心代码覆盖设备与 dtype 元数据、卷积 benchmark 的延迟归属及 2D/3D key，以及既有 BF16 Linear、LayerNorm、图像和前端修复。较后的 FA2 no-fast-math/split-KV/causal 特化和 CUB CCCL3 修复不在该提交中；保留对应独立证据与后续验收。

[结构化证据](b-core-foundation-release-gates-20261215.json) 列出阶段、源码适用性、设备、发布包及原件摘要。原始日志和编译资产保留仓外，旧失败不改记通过。**本次不增加官方 L1/L2/L3/L4 或完整 node 计数，不认证默认依赖安装或 stock baseline。** 既有 HF3/HF3.5 的私有数值上下文不因核心发布自动替换为新提交。
