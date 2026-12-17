# 短行 CUDA softmax 前向及空输入保护

核心 [PR #14](https://github.com/King-Wood-Shen/jittor/pull/14) 已合并到 `cuda`，提交 `3f3d5cd576dd3da284650c3ad5c305cc2bd5e824`，三个文件回读一致。CUDA 的 FP32/BF16 末维不超过 2048 时使用固定 sub-warp XOR 归约，保留 FP32 中间计算与输出存储精度；register/stream 的前后向空行不再启动零 grid。其他设备、dtype、调度及反向数学保持原实现。

Step `266468.0`，qh13，1 张 RTX 4090：原 CUDA 回归 **107 passed / 0 skipped**，24 个空输入路径通过；独立 Native 的 **44 个前向输出全部逐位一致**。原 `[5,16,1025,1025]` 的 84,050,000 个 attention 概率全部一致；在封存 Native 层输入上，完整第一视觉层的 16 个边界也全部一致。条件化重放不证明整模型实际进入该层的上游输入一致。runtime tree `e1377b890cad35e6eda97cd4677425459634b96d`，真实 core SHA `1e36086e4ccc78ab67444dc581262b96df633e9f00a388126b2bbf80ce1a406c`，零回退。

原作业整体仍为 **FAILED 1:0**：同批 16 项独立 BF16 梯度比较失败；本发布不改变其数学，也不将全矩阵标为通过。单独反向修复及 Job266828 尚待 GPU 验收。

最终 tree `dc6aebfe5b81a1c0b10e9ecdf6eae2b4207011ad` 相对 GPU tree 仅增加审查过的包基线。布局/结构 1,588 passed / 6 skips；正常 CPU core 为 Native 98 passed / 44 skips / 1 xfail、Torch 230 passed / 1 accelerator skip。既有 CPU smoke 仅复用未变 CPU 执行路径。正常 wheel/sdist、内容审计与无 allowlist 的默认基线比较通过。最初 sdist harness 从无 Git 的归档目录审计失败，改用真实 checkout 的规范工具后对原构建产物复核通过，旧失败保留。

完整原请求的两次 Mini4B 私有 matched-eager 生成在 `266603.0` 完成控制、共同前缀及 541 个真实 GPU 参数核验，但 **12/12 原 `.01/.01` logits 比较仍失败**：109,878 / 384,240 超差，max abs 0.296875，保留 FAILED 2:0。Native 复用254242.1的 post-forward last-position 原件，不声称已捕获 Native consumer 边界或认证官方默认路由。

[结构化证据](b-short-softmax-forward-component-20261215.json)限定本组件通过范围。不增加官方等级、完整节点、默认安装或 L4；B131 及整模型数值缺项仍未完成。
