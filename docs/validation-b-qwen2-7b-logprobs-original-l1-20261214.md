# Qwen2-7B PT logprobs 验收边界

Native 原例 `263594.0` 已在 qh06 / 1 张 RTX 4090 通过：JUnit 1 passed、0 failed、0 skipped，pytest 55.281 秒。真实 PyTorch 2.13.0+cu130、CUDA 张量预检及执行前后无 Jittor 均已核证，原模型、revision、配置、输入和断言保留。保留 `263492.0` 的 pytest-timeout 缺失失败；补测只复用已缓存 2.3.1 wheel，并先在登录节点完成原节点收集。

复用候选 `263404.0` 与 Native 原日志离线比较：非流式和流式各 21 个已打印 token，token、bytes、top-5 顺序均一致；合计 252 个已打印 logprob 数值全部满足 `.01/.01`，两条最大绝对误差分别为 `9.5367431640625e-7`、`3.814697265625e-6`。只核证原客户端实际打印的 API 数值；原始全词表 logits 和实际加载参数值见证仍缺，完整整模型 L2、默认安装及完整用例仍待验收。已有候选 L1 复用，全部支持计数不变。

[完整证据](../support/evidence/b-qwen2-7b-logprobs-original-l1-20261214.md)。

2026-12-18 已完成[全词表数值及加载参数核对](../support/evidence/b-qwen2-7b-pt-l2-20261218.md)，补齐本配置 L2 和完整验收。
