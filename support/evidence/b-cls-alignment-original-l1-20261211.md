# B 组分类对齐官方完整原流程 L1

固定 [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 的 [`tests/test_align/test_cls.py::test_llm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_cls.py)，候选 `254195.2` 完成原 pytest：**1 passed，0 failed/error/skip**，作业退出0；独立 Native `253452.0` 原流程通过证据直接复用，两端各用一张 RTX 4090。候选四个原训练配置各从0完成到112步，可训练参数汇总哈希均改变，八次原推理各返回200条，fallback=0。

这里是三个不同模型 ID 的四个原配置，不是四个不同模型：

| 顺序 | 原模型与任务 | 原数据 | 候选训练／推理完成情况 |
|---|---|---|---|
| 1 | `Qwen/Qwen2.5-0.5B-Instruct`，seq_cls、2 labels | `DAMO_NLP/jd:cls#2000` | 112步，参数汇总哈希改变，推理批上限1／16各200条 |
| 2 | `Qwen/Qwen2.5-0.5B`，seq_cls、2 labels | `DAMO_NLP/jd:cls#2000` | 同上 |
| 3 | `AI-ModelScope/bert-base-chinese`，seq_cls、2 labels | `DAMO_NLP/jd:cls#2000` | 同上 |
| 4 | `Qwen/Qwen2.5-0.5B-Instruct`，causal_lm | `DAMO_NLP/jd#2000` | 同上 |

原每卡训练／验证batch4、梯度累积4、每配置1 epoch、max_length512、save_steps100、数据拆分比例0.1均保留；两次推理保留load_data_args及右截断。**原函数计算并打印准确率，没有固定准确率门槛断言**；本记录仅声明完整原流程执行通过，不以打印的准确率授予数值或任务质量对齐。

| 验收项 | 证据与边界 |
|---|---|
| 原源码／依赖 | 原test/helper文件 SHA256 `d22f650f93251e3a2b05c7361f0b4a174c794967ac11600720e1345a40ca788a` 不变。Native Torch2.13.0+cu130，两端 Transformers4.56.2；精确模型文件哈希、参数汇总前后哈希及八份推理文件哈希见[公开字段](b-cls-alignment-original-l1-20261211.json) |
| 产品源码身份 | 候选是含公共clip-norm API等core/compat修复的未发布 Git tree `3305bc2b8ef8102f28b56e3ba0fce49e5db7f8fa`，不是可安装commit；loaded core SHA256 `c617485b5dd077fc5172dcf8fc88263999b7b768abdbd14e2555a55aa5d73e2c`。`production_source_changed=true`；本记录不发布这些修复、不隔离其单项作用 |
| 观察与运行时 | 存在只读`sys.setprofile`调用／返回观察和Trainer元数据、可训练参数哈希快照；不声称无observer。没有训练／推理函数替换或运行时数学替换。精确私有模型／数据缓存解析保留原ID、原数据与参数 |
| L2 | 未验收；完整流程、八次各200条及训练哈希变化不替代独立跨后端输出／任务质量／数值核验 |
| L3 | L3仍未验收。前三配置checkpoint100／112的optimizer与scheduler已用受限NumPy数值读取器独立核验：每checkpoint分别337／337／148项状态，全部step从100到112，两类动量均变化且有限，scheduler步数与学习率一致；8项读取边界检查通过，原件SHA不变。第四配置的optimizer／scheduler负载在采证时遗漏，保留哈希不能恢复数值；需另补原112步保存阶段，本轮未提交新作业。Native `weights_only` 的protocol4 FRAME限制不证明原件损坏，也不建立Torch互操作性。不要求跨后端训练逐位一致。 |
| L4／旧失败 | 原源码无明确性能阈值，L4不适用；耗时／显存只用于排程。旧254028数据缓存首错和元数据预检失败均保留，不计原例通过 |

仅将该节点加入CUDA L1，L1总数126→127；完整节点验收、`aggregate_full`和L2/L3/L4计数均不变。默认安装未认证。原日志、JUnit、完整runtime回执、已归档checkpoint负载、模型／数据和推理原文留在仓外；第四配置optimizer／scheduler仅保留哈希，负载缺失。[验证摘要](../../docs/validation-b-cls-alignment-l1-20261211.md) · [English](b-cls-alignment-original-l1-20261211.en.md)。
