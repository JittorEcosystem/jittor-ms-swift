# BF16 register softmax 反向组件

核心 [PR #15](https://github.com/King-Wood-Shen/jittor/pull/15) 已合并 `cuda`，提交 `e4217614af297cb75700ba333d64e9bed0d8eaad`，三个文件回读一致。仅修正 BF16 register softmax/log-softmax 反向：保持 Native 必须先保存的 BF16 `grad*output` 临时值，再以 FP32 归约和相减，最终存回 BF16；log 路径没有乘积临时值。其他 dtype、前向、调度和 streaming backward 数学不变。

首轮 FP32 乘积方案的 `266635.0` 有四项 BF16 softmax 梯度超差。封存数组的纯 NumPy 重放逐位复现两侧差异；补上 BF16 乘积存储舍入后，四组均逐位匹配固定 Native。新增 dense 参考据此保留临时值语义；原断言和 `1e-4/.016` 容差未放宽。旧失败原件保留。

Step **266828.0**，qh04，**1 张 RTX4090，COMPLETED 0:0、归档 exit0**：44 项原有及 dense 梯度回归全通过、零跳过；额外 12 个 softmax/log-softmax dense 检查覆盖 256/512/4096/16384/49152/65536 的 register 长行和向量宽度。44 组独立 Native 输入、upstream、前向和梯度比较均满足原门槛；44 前向、21 梯度逐位一致，不声称全部梯度逐位一致。真实 core SHA `236bd843f47f92701cab59b8d74ed0b396320616adcc3a62ce0cf9d6781f1755`，零回退。

runtime tree `d6103dffec2b2fde563c7e1cb2865755913dc338`；最终 tree `2b457cc065e47addfc96fa301dec9307f0a2f473` 仅多出 AST 完全相同的解释注释和已审查包基线。布局/结构 1,588 passed / 6 skips；12 个变更生成内核离线编译通过。CPU core/smoke 仅复用未变 CPU 执行路径。正常 wheel/sdist、内容审计及不使用 allowlist 的默认基线比较通过。

本组件不认证 streaming backward、全部数学逐位相同或整模型。保留 `266603.0` 原完整 Mini4B 私有 matched-eager 诊断 **12/12 `.01/.01` 向量失败**、109,878 超差 / max abs 0.296875。已过前向范围见[前向证据](b-short-softmax-forward-component-20261215.md)；[本次结构化证据](b-softmax-backward-component-20261215.json)不增加官方等级、完整 node、默认安装或 L4。B131 仍未完成。
