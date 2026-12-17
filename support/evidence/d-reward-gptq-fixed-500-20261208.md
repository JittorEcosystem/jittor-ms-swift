# D 组 Reward GPTQ：固定修复产物的 500 对质量验收

> 2026-12-10后续更新：本页保留历史/限定8192配置结果。原32768完整导出现已通过，但新产物冻结500质量未过；见[当前边界](d-reward-original32768-functional-quality-20261210.md)，不增加完整节点通过数。

[中文](d-reward-gptq-fixed-500-20261208.md) · [English](d-reward-gptq-fixed-500-20261208.en.md)

固定 [MS-Swift ff512877 原节点](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py) `tests/export/test_quant.py::test_reward_model` 的限定 L1 与明确要求的冻结 500 对 L2 已通过。此结论仅覆盖下述修复分支、校准与产物；当前默认依赖版本未因此获得通过。原先失败产物仍保留为历史失败。

| 阶段 | 实际 Step / GPU | 结果 |
|---|---|---|
| 修复后按原测试重建 GPTQ 导出 | `247523.0`，qh06，1× RTX 4090 | 原测试体 SHA-256 `8539fdab3ec359d8c67dcd424e3799ac52ae9a3edbb4d8a8c110fac228ed2f50`；JUnit 1 passed、0 failure/error/skip |
| 修复产物冻结评分 | `248469.0`，qh04，1× RTX 4090 | 500 对、1000 次 forward；51 个参数与全部 logits 均为 cuda:0；独立原生 Torch 2.11.0+cu130 重载 Jittor 导出产物 |
| 复用未量化参考 / 原生量化分数 | `241066.0` / `241892.0`，各单张 RTX 4090 | 全部行身份、token ID 哈希与冻结输入一致；不重跑已过阶段 |

原生参考准确率 0.726，原生量化与修复后 Jittor 量化产物均为 0.716。Jittor 相对原生准确率差为 0，配对 bootstrap 95% 区间 [-0.018, 0.018]，margin Spearman 为 0.9808456097。原预算保持不变：额外错误不超过 10/500，区间下界至少 -0.02，Spearman 至少 0.95，三项均通过。模型质量量化前后仍有 0.01 准确率差，不声称全分数相同。

冻结输入 SHA-256 为 `2c26cd16905164b08054d031eb0abbc183b205aa8668af46fa2965af1bcf0856`。修复权重 1,165,362,261 字节，SHA-256 `818e79bce91f4323ff28ebbc9e7ea751f7593e9f367dca1b7fbd8e2c0ff4b005`；原始分数 SHA-256 `48a6dc6e51e4286d5bec34a2b9a8547fb258ab48375b4a05aeeab39247e67e19`。保持已验证原生加载器的 qzero 处理：磁盘首值 0x77777777，按 GPTQ v1 加载在内存转换为 0x88888888，未修改磁盘权重。不能将独立 PyTorch 重载评分误称为 Jittor 推理内核验收；Jittor 本项执行的是量化导出。

首差诊断在冻结 norm 输入上证实泛型融合 module-call 与 InternLM2 自定义 forward 存在数值差异；单行 GPU 因果复现 `247437.0` 的 2048 元素中有 12 个不同，显式 forward 与原生全部一致。窄修复让 InternLM2RMSNorm 保留其原 forward，在 Python/C++ 两条调用选择路径排除泛型融合。修复后 `247463.0` 该行一致。此单行诊断本身不代替完整质量验收，也不证明所有中间元素逐值相同。

核心基线 `38696f73a830918593b75053b4a59aa160a46508` 加[原样两文件补丁](d-reward-internlm2-rmsnorm-20261208.patch)，补丁 SHA-256 `6fdf2238fe0fa862e9fd7d61fbab21f5f36d724873b76e9dbfcc8baa3bf9c69e`。Swift 私有分支 `4ee48ea6bf9e8417b3ddc31417f05c29121f972c` 保留先前 slow SentencePiece tokenizer、8192-token 校准块及核心 CUDA 13 CUB 兼容条件；尚未声称这些修复已进入默认核心 main。原中英校准、两原始模型分片、完整 JUnit 与导出哈希已核验，未改原断言、500 对样本或原质量预算。

旧产物准确率 0.714、置信区间下界 -0.024 的 L2 失败不改记。此批不新增已计入的 L1 节点数。原例无训练/恢复，L3 不适用；无性能断言或性能声明，L4 不适用。评分约 54 秒，进程树采样峰值 1780 MiB（500 ms 采样可能遗漏瞬态），只作调度参考。

[机器可读验收摘要](d-reward-gptq-fixed-500-20261208.json)保存各证据哈希。私有完整验收回执 SHA-256 `74525d7a91f6828b4b011fa22ef28b5b112a6a90890052968179f9c66d6fd42d`；原始输入、评分、日志、环境与 JUnit 仓外留存。
