# A 组数据集与工具消息两条 CPU 原例

固定 MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`。本批补齐 Candidate，复用独立 Native 已通过阶段：

- `tests/llm/test_custom.py::TestCustom::test_custom_dataset`
- `tests/llm/test_template.py::TestTemplate::test_tool_message_join`

Candidate 在 Apple ARM64、Python 3.11.18、NumPy 1.26.4 上经公共 Torch shim 实际运行，两个节点均 setup/call/teardown 通过、零跳过，真实 CPU tensor 探针通过，fallback=0。Native 原件来自独立 x86_64 CPU 环境，原例三阶段均通过；九项下游版本与 Candidate 相同。Swift 为真实 wheel 安装，532 个文件的 SHA 在运行前后及 Native 之间均匹配固定源码。框架运行时为 `c9f110a` 加公开回执中记录的 Mac 类型绑定补丁；不冒称运行于未改动的 C9 或当前默认安装。

仅复用相同精确公开资产：STS-B revision `8363f97a07485d7558ce484207a5504563de5b9b`、Qwen2.5 processor revision `16c174980d8a1492910551634b4969e69cdc2444`。本地 resolver 与 Native 已验证版本相同，只映射资产路径和原 literal 对应的 registry 类型。未拉取模型权重，未更改上游测试、生产数学或原断言。

L1 与原例 CPU 行为成立：数据集 5749 行和有序字段 `messages,dataset`；`react_zh`、`qwen_zh` 两种模板的完整解码字符串均等于原 ground truth。行为对照只覆盖这些原断言，未观测的全部预处理行不宣称相等。没有可微数值/梯度路径、训练/状态轨迹或原性能 benchmark/阈值，相应 L2 数值、L3、L4 不另造测试，不授 CUDA 等级。第一版缺 `json_repair` 导入失败、第二版数据缓存默认目录不可写均保留；补固定轻依赖并为本组指定可写缓存后，只重试缺项，已过模板不重跑。

本批后 CPU **14/22 通过，8 未完整验收**：4 官方条件跳过、1 内部提前返回、3 真实待恢复项分别保留。GPU 仍 **43 完整／65 剩余**，两者独立计数。[逐项证据、版本与原件 SHA](a-cpu-data-template-original-20261214.json)。不认证全库、模型推理、训练或性能。

源码最小修复已发布为 `bb7bd8835f5e80e6007bcdbcadaec7c34c7a61cc`，并建立[独立草稿 PR #10](https://github.com/King-Wood-Shen/jittor/pull/10)。已执行的两个生产源码文件 SHA 与该提交一致；原运行回执保留当时 dirty 基线/补丁 SHA，不追改为 clean 执行。广域门禁失败保留，不认证主线或默认安装。
