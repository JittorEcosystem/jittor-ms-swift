# B 组 InternVL2.5-1B-MPO 官方原例 L1

固定 [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 的 [`tests/test_align/test_template/test_vision.py::test_internvl2_5_mpo`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)，候选 `254192.2` 在一张 RTX 4090 上完成原 pytest：**1 passed，0 failed/error/skip；英文与图片中文两项原固定 gold 均精确通过**。这是候选原例 L1 记录；**Job 与 Step 仍为 FAILED**，原因是 pytest 完成后，runner 采集设备 UUID 元数据时访问缺失的 `_DeviceProps.uuid`。原始失败状态保留，不称作业成功。

| 验收项 | 证据与边界 |
|---|---|
| 原例 | 原模型 `OpenGVLab/InternVL2_5-1B-MPO`，BF16、Transformers 4.46.3、tokenizers 0.20.3；seed 42、max_tokens 128、temperature 0、repetition_penalty 1；原英文问候和原猫图中文请求不变，两条固定断言均保留 |
| 原源码 | 原函数及 helper 文件 SHA256 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`，pytest 前后字节校验通过。入口恢复 `__main__` 导入绑定、使用冻结的旧 model-type 注册别名、解析精确私有资产并只读核对模型；没有改原断言 |
| 精确资产与加载 | 原 checkpoint SHA256 `6713424c3bfad7ad94798f8627ff4aa9bc4dbc22cc50d5b3c35c17b732ca5aec`；637 个参数张量逐 key、shape、BF16 数值与 checkpoint 相同；938,193,024 参数均在 cuda:0/BF16。15 个运行时文件哈希见[公开字段](b-internvl25-mpo-original-l1-20261210.json)，完整 20 文件原资产包仓外核验；猫图 SHA256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da` |
| 修复身份 | 候选 Git tree `3305bc2b8ef8102f28b56e3ba0fce49e5db7f8fa` 是含产品源码改动的未发布修复快照，**不是可安装 commit**；已加载 core SHA256 `c617485b5dd077fc5172dcf8fc88263999b7b768abdbd14e2555a55aa5d73e2c`。含 RMSNorm、Linear、公共 FlashAttention、原生 Var CPU cat 等修复，本记录不发布修复、不推断单项因果；没有运行时数学替换或 module/tensor hook |
| pytest 后核验 | 原 runner 在元数据异常前已再次校验原源码、core 前后一致及 fallback=0。原 `runtime-end.json` 未写出且未补写；随后 runner 的 JUnit 二次检查未执行。独立衍生 stage-verification 核对原 JUnit、32 个原归档文件 SHA 与 sacct 数字 Step，明确标为衍生记录，未篡改原件 |
| Native 参考 | `248957.0` 英文固定 gold 通过，后续图片中文固定 gold 失败；**Native 原例未全过**，不声称双端原 pytest 通过；本次未重跑 Native |
| L2 / L3 / L4 | L2 未验收：候选固定 gold 通过不证明 Native 数值或任务质量对齐。原源码没有训练／恢复要求或明确性能阈值，L3/L4 不适用；耗时和显存只用于排程 |

仅增加该节点 CUDA L1 一条；完整节点验收和 `aggregate_full` 计数不变，默认安装未认证。原日志、JUnit、失败 Job 状态、模型／媒体、Native 失败及衍生核验均仓外留存。[验证摘要](../../docs/validation-b-internvl25-mpo-l1-20261210.md) · [English](b-internvl25-mpo-original-l1-20261210.en.md)。

## 2026 年 12 月 17 日原生复测

PyTorch 2.13.0+cu130、Transformers 4.46.3 与 FlashAttention 2.8.3.post2 在 cscg-qh06 单张 RTX 4090 上通过 `274557.0`，耗时 44 秒。保留旧模型类型别名和入口导入，原函数与辅助函数 AST 一致。25 份输入校验通过，637 个 BF16 参数张量均在 cuda:0。英文问候和图片中文三句全文均与官方预期一致。旧原生 `248957.0` 缺少 FlashAttention 2，未生成第三句。

复用候选 `254192.2` 通过的文本断言。其 UUID 采集失败状态保留。两端尚缺完整逐步 logits 和缓冲区比对，L1 不重复计数，L2 和完整节点计数不变。 [设备与回执摘要](b-internvl25-mpo-native-274557.json)

## 2026 年 12 月 18 日数值复核

原生 `274612.0` 与 Jittor `274618.0` 在 cscg-qh06 各使用一张 RTX 4090，原有两条文本断言均通过，两个 Step 均成功。候选回退为 0。首次采集 `274613.0` 因编译产物摘要不同在模型运行前结束。后续采集独立核验源码树 `3305bc2b`、补丁及重编译核心 `2535eca5`，保留原 L1 的设备采集失败记录。

**L2 未通过。** 两端 637 个参数均匹配 checkpoint，25 个缓冲区逐值一致。按预先设定的绝对和相对容差各 0.01 比对，每步 151674 维的 logits 在 67 步中均有超差，最大绝对差 1.296875。原生记录 362 个数组，候选记录 361 个，缺少视觉输入 pixel_values。无法据此确定视觉差异的首个来源。此次只补充证据，保留既有 L1，完整验收计数不变。 [逐步比对](b-internvl25-mpo-comparison-274618.json)

## 外部 FlashAttention 编译选项对照

单张 RTX 4090 上的 275978.0 通过原始功能断言，回退 0 次。使用独立的 JITTOR_FLASH_ATTN_EXTERNAL_WHEEL_MATH=1 配置。与原生 274612.0 对照，637 个参数逐值匹配检查点，362 条记录齐全，25 个缓冲区及前 29 步纯文本 logits 完全相同。图像像素值相同，采集的 dtype 标签不同。视觉输出和图像嵌入超差，后 38 步 logits 也超过原有容差（rtol 和 atol 均为 0.01）。保留已有 L1 计数，L2 未通过。

[8f5eb88d2](https://github.com/King-Wood-Shen/jittor/commit/8f5eb88d2c51c84e08aeb154c9071403cadaa96b) · [JSON](b-internvl25-mpo-comparison-275978.json)
