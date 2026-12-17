# D 组 GPU 原例：六项限定结果

> 2026-12-10后续更新：本页保留历史/限定8192配置结果。原32768完整导出现已通过，但新产物冻结500质量未过；见[当前边界](d-reward-original32768-functional-quality-20261210.md)，不增加完整节点通过数。

[中文](d-original-gpu-six-20261209.md) · [English](d-original-gpu-six-20261209.en.md)

固定 [MS-Swift ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。本次新增 Qwen2 流式原例的双端 GPU 功能验收，并复核已有五项的适用等级；完整验收清单只登记其中五个未缩减原始工作量的节点。每项只在所列固定模型、私有修复/fixture 与依赖配置内成立，不认证默认固定依赖。D 当前均衡责任为 23 个标识：18 个 GPU、5 个 CPU-only；此处保留六项限定阶段结果；五项原工作量范围已闭合，另 13 个 GPU 标识仍未完成，没有官方跳过。历史四组索引中的 collected 数保留其原口径，不作为当前调度分母。

| 原官方 node ID | 原生 Step | Jittor / 质量 Step | 适用验收结果与证据 |
|---|---|---|---|
| `tests/export/test_quant.py::test_bert` | `236600.0` | 原例 `239500.0`；质量 `239573.0/.1/.2` | 原例 L1 与冻结500留出集质量预算通过；逐值 logits 不同保留。[证据](../../docs/validation-d-export-bert-gptq-original-20261205.md) |
| `tests/export/test_quant.py::test_fp8` | `239507.0` | 原例 `239604.0`；质量 `244836.0`、`244838.0`、`244849.0` | 原例 L1 与512条/63484输出token的PPL预算通过。[证据](../../docs/validation-d-export-fp8-native-20261205.md) |
| `tests/export/test_quant.py::test_reward_model` | 限定8,192块原例 `239522.0`；评分 `241066.0`、`241892.0` | 修复导出 `247523.0`；质量 `248469.0` | 仅8,192块固定产物L1/500对质量通过；原默认32,768块OOM仍未完成，不计完整验收。[证据](d-reward-gptq-fixed-500-20261208.md) |
| `tests/infer/test_mllm.py::test_infer` | `243418.0` | `247187.0` | 原始文本/图像功能与输出复核完成；无原数值等式断言，不增加数值对齐信用。[证据](d-infer-cli-stream-cuda-20261208.md) |
| `tests/infer/test_mllm.py::test_stream` | `243429.0` | `247032.0` | 两次只消费首条文本流；不计未消费图像流，适用范围已复核。[证据](d-infer-cli-stream-cuda-20261208.md) |
| `tests/infer/test_infer.py::test_stream` | `247373.0` | `251620.12` | 新增原体GPU执行与原输出复核，细节见下文。 |

上述每个计算 Step 均为一张 RTX 4090，原断言结果和失败历史按各自原件保留。三项量化只按预先固定的任务质量预算通过，不声称所有张量逐值相同。三项生成原例未含跨框架数值参考或断言，按原源码和测试目的不新增逐 token/logits、PPL 或扩展样本矩阵，独立逐值数值对齐仍未测且不计通过。六项原体均无训练/恢复要求，L3 不适用；无原例或用户性能要求、无性能声明，L4 不适用。

## 新增 Qwen2 流式原例

原体 SHA-256 `c807eb79b698df8fdffc4f600205d4d0fc00c946729b48fd4d33e981e5f1970d`，fixture 仅提供原 standalone 的 transformers 分支。固定 Qwen2-7B-Instruct 版本 `39693e977abe9d530648468641ad032a02ba93f7`，四分片共 15,231,271,872 字节，在本 Job 独占临时盘完整验签；BF16、max_batch_size=16、temperature=0、stream=True、logprobs=True、max_tokens未设，均保留原配置。每次建立100个请求，原体两次各只消费gen_list[0]；不是100或200条消费完成。

候选在 qh04 的 `251620.12` 使用一张 RTX 4090（物理索引3、CUDA逻辑0），Job与计算Step均COMPLETED 0:0，JUnit 1 passed、2个原有未await警告。339个BF16参数、实际logits均在cuda:0，90次前向，fallback0。原生累计生成86token，候选90；首条打印回复一致且非空，回答原身份问题。第二条流只消费不打印，不声明其文字或完整token/logprobs一致；未消费的99条流和原warning不扩展为异步API通过。

候选核心为 `38696f73a830918593b75053b4a59aa160a46508` 加已记录 `6fdf2238` InternLM2选择器补丁，Transformers4.48.3；本项没有加载Qwen2-VL私有位置桥。原官方测试未改，观察插件只记录设备、前向和输入/输出边界。Job总22分42秒，计算Step8分18秒，含冷编译；500ms进程树采样峰值15,202MiB可能遗漏瞬态，只用于后续排程，不作性能对照。

[机器可读摘要](d-original-gpu-six-20261209.json)记录逐节点证据和哈希。新流式验收回执 SHA-256 `c45ad5b21480d508e2e4729a109fc2ff84bc3748cedce1298a45dd9e06554326`，JUnit SHA-256 `298ecce2c8d8fd969cd35c7365b64af0be7eb24f128a8cfb6c68deae0856f980`。完整原始日志、观测和资产回执仓外留存。本次 CUDA L1 只新增一个节点；其他五项不重复增加 L1，CPU-only不计GPU通过，D组整体仍未完成。

## Reward 默认工作量边界

复核发现私有提交 `4ee48ea6` 明确执行 `block_size = min(block_size, 8192)`。原默认32,768块在原生 `239516.0` 产生单次32GiB注意力张量申请并OOM；`239522.0`、修复导出 `247523.0` 与500对质量 `248469.0` 均须保留8,192块限定。因此本批完整验收清单只增加BERT、FP8、两条MLLM和Qwen2流式五个GPU节点，Reward不在该完整清单内。原断言测试体未改不等于原内部工作量未改；已有8,192块质量通过不外推32,768块通过。恢复须保持原块长并作内存等价实现修复，或取得适合原配置的大显存单卡；本轮不重跑已证OOM，先推进已就绪缺项。

后续同日更新：两条logprobs原例已补齐，最新D累计7项见[后续验收](d-logprobs-original-cuda-20261209.md)。本页5项/13未完成是当批快照，Reward默认32,768块边界不变。
