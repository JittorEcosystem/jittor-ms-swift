# B 组 Mini-InternVL-4B（Phi3）官方原例 L1

固定 [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 的 [`tests/test_align/test_template/test_vision.py::test_internvl2_phi3`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py#L198)，在 Native `253541.0` 与候选 `254019.4` 各用一张实际 RTX 4090 完成原 pytest：各 1 passed，0 failed/error/skip/xfail，setup/call/teardown 通过，退出码 0；候选回退计数 0。

原模型为 `OpenGVLab/Mini-InternVL-Chat-4B-V1-5`，两端 BF16、Transformers 4.46.3，原请求保留 seed 42、max_tokens 128、temperature 0、repetition_penalty 1、空 system；默认模板与 Jinja 各执行问候及图片生成，共四次。**本函数没有响应相等或固定文本断言**，L1 仅表示这一完整原流程无错误完成。原函数及 helper 字节不变，文件 SHA256 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`；入口仅恢复原 `__main__` 导入绑定、解析精确私有模型与媒体夹具，并做只读构造元数据核对。

| 验收项 | 证据与边界 |
|---|---|
| 资产 | 18 文件、8,294,481,852 字节，原模型权重和远程模型代码的逐文件 SHA 见[公开字段](b-mini4b-phi3-original-l1-20261210.json)；猫图为原 URL 字节，SHA256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da` |
| 实际执行 | Native Torch 2.13.0+cu130；候选模型 4,146,855,936 参数均记录为 cuda:0/BF16，实际单卡、零回退；此图像流程确实执行，不能仅从模板文本标记推断 |
| 修复身份 | 候选是尚未发布的 core/compat 修复快照，Git **tree** `3305bc2b8ef8102f28b56e3ba0fce49e5db7f8fa`；该 tree 不是可安装 commit。已加载 core SHA256 `c617485b5dd077fc5172dcf8fc88263999b7b768abdbd14e2555a55aa5d73e2c` |
| 源码与运行时 | `production_source_changed=true`：快照含 RMSNorm、Linear、公共 FlashAttention、原生 Var 的 CPU cat 放置等修复。本记录不发布这些修复，不声称只是环境设置；`runtime_math_override=false`，候选没有 module/tensor hook 数学替换 |
| L2 | 待验收。四次 input IDs 相同，长度 6/1320/6/1319；两次问候各 21 个生成 token 逐位相同。图像回复在第 12/45 个生成 token 分叉；Native 长度 21/104/21/128，候选 21/128/21/122。措辞差异本身不自动判定数值失败，也不授予跨后端数值／任务质量通过 |
| L3 / L4 | 按原源码不适用：无训练／恢复和明确性能阈值。耗时与显存仅用于排程 |

只增加该节点 CUDA L1 记录；完整节点验收与 `aggregate_full` 计数均不增加。默认安装、该节点 L2、B 组完整责任清单仍未完成。原始日志、JUnit、设备和 loaded-core 回执、完整模型／媒体及旧失败均仓外保留。[验证摘要](../../docs/validation-b-mini4b-phi3-l1-20261210.md) · [English](b-mini4b-phi3-original-l1-20261210.en.md)。


## Embedding 修复源码的完整原例复测

`254377.1` 在单张 RTX 4090 上完成相同原 pytest：1 passed、0 failed/error/skip，根作业及 Step 均为 COMPLETED 0:0，fallback 0。原模型、媒体、请求及四次 input IDs 保留；全部 4,146,855,936 参数仍为 cuda:0/BF16。只在原修复树3305上叠加已确认的 Embedding padding 梯度门控修复，新 Git tree 为 `8e831399d3b3b4f240f81723b9c08f1807b4a418`，已加载 core 仍为 C617；此 tree 仍未发布为可安装源码。原函数、helper 和断言字节不变，没有 forward/generate 替换或数学 hook。

真实 `[32020,3072]` BF16 权重及原 `[1,1320]` IDs 的 before 对拍 **254306.1/254306.2**：padding=32000 时，Native输出BF16，旧候选错误提升为FP32。修复后 `254338.1` 复用同一 Native 参考，forward值、公开及物理dtype、受控重复索引与padding梯度精确匹配；`254338.2` 的12项CUDA回归全部通过、零跳过和回退，覆盖三种浮点dtype、Inf/NaN/负零、模块负padding及原max_norm语义。18个模型文件、8,294,481,852字节已在申请原例GPU前完成全SHA核验。

新源码四次生成长度为21/128/21/54，和复用Native的图像回复在第12/16个token分叉。这里仍只接受L1；未以末尾cast掩盖dtype错误，也未将组件通过或措辞差异换算为模型L2结论。原L3/L4不适用，默认安装未认证；本次复测不重复增加既有L1或完整节点计数。旧3305结果与失败原件保留。

## 当前源码的默认配置原例复测（2026-12-16）

候选 `268644.0` 在 qh07 使用 1 张 RTX 4090，原 pytest **1 passed、0 failed/error/skip**；作业和数字 Step 均 COMPLETED 0:0。默认构造器没有新增参数，默认模板与 jinja 共四次生成完整执行，原 max_tokens=128、输入、BF16、随机种子和官方函数保持不变。四次生成长度为 21/128/21/54，结束后 541 个参数均有实际 CUDA 设备存储，fallback=0；本轮未重读全部参数值。

源码为未发布 Git tree `56ccac15cb9a32099e079fa5abe927c60a7d8982`（基线 commit `e4217614af297cb75700ba333d64e9bed0d8eaad`），实际 core SHA256 `79fed6fe4f97edb47a7a19803abaddfe1270329b887d03d51f637e17eb935cda`。该快照包含 CUDA Python 标量除法、公共 FlashAttention 窗口/因果边界及 NVRTC 加载修复；它不是当前可安装 commit。本证据不发布这些公共源码，也不认证默认安装。

此前 `268437.0` 的 76 个 CUDA 组件通过直接复用。剩余四个 BF16 模型头形状节点在本 Step 全部通过、零跳过；这些节点显式关闭外部 native FlashAttention 入口，验证公共 facade 的 CUDA SDPA 回退边界，不等于 fused FA2 内核验收。旧失败与加载错误保留。

本次只补充既有 L1 的当前源码复测，不新增 L1 unique 或完整节点计数。完整数值 L2 仍待验收；L3/L4 对此原函数不适用。整卡采样峰值 10,322 MiB，仅用于排程，不是分配器峰值或性能通过。JUnit、四次生成 ID 摘要和回执哈希见[公开字段](b-mini4b-default-revalidation-20261216.json)；原始日志、资产与缓存仓外保留。


## 实际输入布局诊断（不新增验收）

270550.0 的强制物化快照确认为实际layout7，五raw NPY/布局/no-alias与归档SHA合格；五项同步前均无独立raw记录、数值位均UNKNOWN，其中仅V/bias当时未驻留；fusion已改变，不授plain保真、整模型L2或根因排除。只复用既有L1，原分母/等级不变。见[诊断边界](b-mini4b-actual-layout7-diagnostic-20261216.md)。
