# D 组 CLI 与多模态推理 Jittor CUDA 验证

[支持证据](../support/evidence/d-infer-cli-stream-cuda-20261208.md)与本页保持同一范围。固定上游为 [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。

| 原节点 | 原生侧 | Jittor 侧与真实设备 | 有效结论 |
|---|---|---|---|
| [`test_main.py::test_cli`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_main.py) | 复用 `243442.0`，1 passed | `247048.0`，qh04/s1，1 张 RTX 4090（物理 3），8 CPU、96 GiB；Job/Step `COMPLETED 0:0`，官方 JUnit 1 passed | 固定 `Hello`、`exit`；非空回复后退出。730 参数均在 CUDA，10 次 logits 前向在 `cuda:0`，fallback 0 |
| [`test_mllm.py::test_stream`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_mllm.py) | 复用 `243429.0`，1 passed | `247032.0`，qh04/s1，1 张 RTX 4090（物理 1），8 CPU、96 GiB；Job/Step `COMPLETED 0:0`，官方 JUnit 1 passed、2 warnings | 保持 `temperature=0, stream=True, logprobs=True`。两次消费文本流，共 387 次 CUDA logits 前向，fallback 0；没有消费图像流 |

两条候选均加载固定模型版本 `ddf2be4f398218a8bd809b0d73c4bbe193c48f9e` 的五片权重。参数中 729 项为 bfloat16、1 项为 float32；全部参数实际在 CUDA。CLI 冻结 stdin SHA256 为 `57f97677b26e9f0cffd4654296f0da92284dfc17cf2d07cde6d1a925ce644781`，实际回复 “Hello! How can I help you today?”。CLI 的测试源码 SHA256 为 `cf2fcc9ab7ffc3a0ee4fb08f8f3f84bc440731869ca07c8b8435f7a6f8933202`，流式源码为 `92b3bf38c51ab5b58a0a631f957259d540dc3eb5123e64b078bbfe3f6ecab7c5`。

候选核心为 `38696f73a830918593b75053b4a59aa160a46508`，Transformers 为 4.48.3；原生复用环境为 Torch 2.6.0 与 Transformers 4.51.1。候选使用仓外私有 fixture，并在 Qwen2-VL 生成入口对齐位置编码处理；私有边界修复 SHA256 为 `16bd74f14393345b71d7004e7584d32cd1f28744f1cf54a0e96d260ac62b7c3d`。本次没有向默认安装包新增运行时桥，也不声称当前默认依赖通过。原函数、原请求和断言未改；不同运行时版本的功能成功不构成跨框架数值一致证据。

流式原函数只遍历第一条文本生成器两次，未等待图像协程的 2 条 warning 原样保留；不由此授予图像流通过。CLI 不等于 `test_cli_jinja`，非流式图像原例的候选失败也不被本批覆盖。500 ms 采样显存峰值分别为 16,552、16,772 MiB，不等于完整峰值，不作 L4 性能结论。L2 尚未验收，原例无训练恢复断言，L3 不适用。完整单测行仍开放。

原始日志、模型、运行目录和完整验收材料留在仓外。已验原件 SHA256：

| 原件 | CLI | 文本流 |
|---|---|---|
| 官方 JUnit | `60d7954b2ff0ecb79bee022dc06132b7f3a3e2ee22c3f0ab854ea239466440e3` | `ac3ed39355a15ca9f002c4b10807cc063640e62d2ce7e8a6285ad028027a4645` |
| 原始 console 文件 | `13487573455364ee3cabd7f452f3811c83c46116a805aadf9837c259c5d5f20b` | `8a4765e384f12eedaabdd20f5a12469baeb9f6d284316bffe603beb7979f3f1f` |

仓外本批接受记录 SHA256：`b03254bd05311a0c151b2f8e14f4be8d084ace44542c632d047b1fcd9b08b58c`。该记录绑定各自原件、已复用原生 Step、真实 CUDA 参数/前向、零 fallback 和 Slurm 终态，只接受上述两条限定 L1。

## 同日追加的两条限定 L1

| 原节点 | 原生复用 | 候选正式运行 | 实际范围 |
|---|---|---|---|
| `tests/infer/test_mllm.py::test_infer` | `243418.0` | `247187.0`，qh04/s1，1 张 RTX 4090（物理1），8 CPU/96 GiB；Job/Step COMPLETED 0:0，JUnit 1 passed | 同一原文本、同一原 URL 的冻结图像均有非空回复；775 输入 token、268 生成 token、2 样本；268 次 CUDA logits 前向、fallback 0 |
| `tests/infer/test_main.py::test_cli_jinja` | `243440.0` | `247207.1`，qh04/s1，1 张 RTX 4090（物理3），8 CPU/96 GiB；Job/Step COMPLETED 0:0，JUnit 1 passed | 原例显式 Jinja 模板，固定 Hello/exit，实际回复 “Hello! How can I help you today?”；10 次 CUDA logits 前向、fallback 0 |

同一固定模型、核心、Transformers 4.48.3、730 个 CUDA 参数及其精度分布继续沿用。非流式通过绑定 R6 私有边界桥 SHA256 `4cea57aa418ca9d7534e75d92f231d181cf3fa8c7571754b6c108124ed9b9d9a`，Jinja 沿用上文桥 SHA256 `16bd74f14393345b71d7004e7584d32cd1f28744f1cf54a0e96d260ac62b7c3d`。图像为 813,102 字节，SHA256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`；只验证同字节传输桥，不宣称现场网络取图。500 ms 采样峰值分别为 17,574 和 16,552 MiB，不作 L4 结论。

非流式此前的 246818.1、246862.0、246948.0、247026.2、247105.0 失败均保留。R6 只支持其已执行的功能结论，未发布为通用 factory/concat 核心修复。原生与候选的自然语言文本及生成 token 数并不完全相同；没有据此授予独立 L2。原仓范围与已明确数值要求分别核对，不新增自然语言逐字一致门槛。

| 原件 SHA256 | 非流式 MLLM | Jinja CLI |
|---|---|---|
| 官方 JUnit | `d3a3f5cf79c6b9222d8c95208866bab4c672effa115bb0369a60f86bbc70a715` | `751b9d6352bc2c7ceedf9008310a5c229c982b3ee6fe6dcecb35188de4b75533` |
| 原始 console | `cc554572937e4f18f6b3b5bce983ab5aa308fe02ab2e0a227e2a02474aa947ff` | `8e7aa534d0bcabd957d62cf5972650f877b57c59a92a6a8e720b89644dd846b9` |

仓外追加接受记录 SHA256 为 `03608ce8944d7dbc0f707df0556141d031d19f6fb66c2b8ec101c2f5009da831`。两批合计四条条件 L1，独立 L2、默认依赖与全组支持仍未验收；stream 的图像生成器依旧未消费。

## 两条 MLLM 原例的剩余范围

原体、现有输出与适用性已离线复核：在已列条件下无需额外 GPU 实验；独立逐值 L2 未测，不授予数值通过；L3/L4 不适用。图像流未消费和默认依赖未验边界保留。详见[原例范围复核](../support/evidence/d-infer-cli-stream-cuda-20261208.md#原例范围复核两条-mllm-节点)。
