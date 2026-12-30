# Qwen2-0.5B 三项官方原例 CUDA L2

固定 MS-Swift 4.5.2 上游 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`。本页只授予 `tests/infer/test_transformers_engine.py` 下三项原例的独立 CUDA L2；精确模型是官方源码中的 `Qwen/Qwen2-0.5B`。保留原消息、batch4/1/1、temperature0、max_tokens32/32/16 和 stream 配置，未替换模型或削减生成。官方文件 SHA256 为 `1dacd27eb825f55fd213df70e4e2dc8072c72e9ec6bda1983f955557f6ebf536`。

`261093.4` 原 pytest 断言 3 passed、0 failure/error/skip。`261093.5` 对完整原请求生成轨迹采集并独立重算数值，复用独立 Native PyTorch `248461.0`，未重跑 Native。两步各实际使用 1 张 RTX 4090；Slurm GPU token `2` 是 GPU 标识，不是 2 卡。

| 原官方 node ID（文件前缀同上） | forward 次数 | 比较数组数 | 末位置全词表 logits 行数 | 最大绝对误差 | 本次等级 |
|---|---:|---:|---:|---:|---|
| `test_batch_infer` | 32 | 128 | 128 | 0 | L2 通过 |
| `test_stream_infer` | 19 | 76 | 19 | 0 | L2 通过 |
| `test_single_infer_with_system` | 16 | 64 | 16 | 0 | L2 通过 |

全部 67 次 forward、268 份数组满足原 `atol=.01, rtol=.01`。每次比较末位置的完整 151936 词表 logits，而非仅 argmax 或抽样词项；全部 logits 有限且逐字节相同（包含 signed zero），argmax、输入 tokens、attention masks、position IDs 以及最终响应全部一致。290 个实际 CUDA BF16 参数的完整状态 FP32 值 SHA256 两端均为 `5e45ee33093d7121857ae197bc6ebecc2db2edd13480705e2cd686fb49e71238`。另以原始 bytes 独立复核全部 268 数组，Native／候选规范聚合 SHA256 同为 `3d098d04709b24a798c8c5f7e5568154a2846561f95b9bcc5971c008c8bc01e3`。采集为 unhooked，原采集器的 diagnostic 标签保留，L2 判断另由全量原件独立复核作出。

候选实际 Transformers 为 4.46.3；私有 22 文件集成源码 tree 为 `e7d799ef03eeca4f1383a98731e9ab9723ad8f77`，基于 `bb35b7f56d9d3bbc18c0c55988281c4b8f7b1721`。真实核心 SHA256 为 `746f2f652326253c162ed010d5f4ca70d84a54a403cc80c95eeb6ad74c7fbdd5`，设备准入已核真实 current build stamp。FA2 实际命中 1608 次，无 miss，候选 fallback 为 0。共享 BF16 默认有偏置 Linear 的 Native preference／首候选选择及错误缓存修复作为源码条件记录，不将组件修复等同于官方用例通过。

底层回归单列：29a6 祖先源码的 `261054.3` native 2 项与 `261054.4` Torch 精度／梯度／HVP 26 项结果按适用范围保留；当前 e7 源码 `261093.3` 仅重测了改动后的 offset 对齐 1 项。它们均为组件证据，不额外增加官方通过，也不证明全部 22 文件或整棵核心已验收。

完整归档清单共 32 个条目、305,070,480 字节（包含复用参考链接的重复计数），已独立二次读取逐项 SHA256 核对。原始 NPZ 保留仓外；小回执、JUnit、比较结果与复核结论另行归档。运行时 API 报告峰值 allocated 1,532,647,936、reserved 1,582,301,184 字节，只用于容量和调度，不据此授予 L4。见[结构化证据](b-qwen-original-l2-20261213.json)。

本次仅 L2 增加 3 项，已有 L1 保留，不新增 L1/L3/L4 或完整节点。推理用例的训练 L3 不适用，原例没有明确性能阈值，本批不授 L4。当前核心集成尚无可安装发布 commit，默认依赖固定版本亦未认证；旧失败原件保留，其他模型、请求、尺寸、运行时和默认安装不由本结果推导通过。

## 2026-12-17 完整验收复核

上文增量仅指 12 月 13 日的 L2 批次。本次核对原始 JUnit、独立数值结论及逐字节复核文件，三份 SHA256 均与结构化证据一致。三项原例均已通过 L1、L2。前两项的统计断言只检查样本和生成 token 数为正，第三项只检查响应结构及内容。三项均无训练流程或性能门槛，L3、L4 不适用。按上述实测配置将三项计入 [B 组 CUDA 完整验收](../accepted-unit-nodes.json)，各等级通过数不变。
