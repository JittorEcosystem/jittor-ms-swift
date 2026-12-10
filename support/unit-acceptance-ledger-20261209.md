# CUDA 官方单测验收台账 · 2026-12-09

本批记录固定上游版本 MS-Swift 4.5.2（`ff5128777dd3dc5538f1a95fbcc29442c327d7d2`）的已核验结果。测试使用 RTX 4090，沿用精确官方 node ID 与原断言。各行只覆盖当时验证的配置，含必要候选修复。完整验收计数仍以[去重后的完整验收清单](accepted-unit-nodes.json)为准。此处不扩展为额外的跨后端逐元素数值一致、性能或默认安装结论。

| 组别 | 官方 pytest node ID | Slurm Step | RTX 4090 卡数 | 已验证范围 |
|---|---|---|---:|---|
| E | `tests/train/test_gkd.py::test_multi_turn` | `248405.0` | 1 | 多轮 GKD 原断言通过。 |
| E | `tests/test_align/test_template/test_llm.py::test_deepseek_r1_distill` | `249432.0` | 1 | 修正 DeepSeek R1 Jinja 历史消息中思考结束后的换行后，原断言通过。 |
| E | `tests/train/test_kto.py::test_mllm` | `250949.0` | 1 | 修复候选的训练、LoRA 合并及推理原断言通过。 |
| E | `tests/train/test_kto.py::test_llm` | `251356.0` | 1 | 文本 KTO 官方原断言通过。 |
| E | `tests/train/test_liger.py::test_sft` | `251037.0` | 2 | 原双进程 DDP 两个 rank 各通过一个 JUnit 用例，包含 checkpoint 推理。 |
| F | `tests/test_align/test_template/test_vision.py::test_deepseek_vl` | `251135.0 / 251364.0` | 1 + 1 | Janus 1.3B，PyTorch 与 Jittor 各通过原断言。 |
| F | `tests/test_align/test_template/test_vision.py::test_llava_onevision_hf` | `248096.0 / 250872.0` | 1 + 1 | LLaVA-OneVision，PyTorch 与 Jittor 各通过原断言。 |
| F | `tests/test_align/test_template/test_audio.py::test_step_audio2_mini` | `249415.0` | 1 | Step-Audio-2-mini，原生侧原断言通过。 |
| G | `tests/app/test_app.py::test_mllm` | `250969.0` | 1 | 原例启动成功、HTTP 就绪、正常关闭。 |
| G | `tests/eval/test_eval.py::test_eval_mllm` | `250619.0` | 1 | 仅原生侧官方评估原断言通过。 |
| G | `tests/eval/test_eval.py::test_eval_url` | `250713.0` | 1 | 仅原生侧 URL 评估原断言通过。 |

## 可复用的验收经验

- 有效的历史阶段直接复用，失败先定位到最小边界。DeepSeek R1 先核模板序列化结果，将修改收敛为历史消息中的换行处理。
- 上卡前校验精确资产和官方 node，验收时回读实际设备和 JUnit。Liger 保持原双进程 DDP，逐 rank 核对；推理保留原生与 Jittor 两侧的独立记录。
- UI 启动用例按 HTTP 就绪和受控关闭登记。只有原生评估原件的条目按原生侧登记。原始日志和模型留在仓外。

<a id="abc-unit-acceptance"></a>

## A/B/C 组验收记录

| 组别 | 官方用例或批次 | 已验证范围 |
|---|---|---|
| A | [SFT 断点续训和模板训练](evidence/a-sft-originals-20261208.md)、[DPO minimal](evidence/a-dpo-minimal-original-20261208.md) | 三个原例的 CUDA L1 已计入。各自原例训练、保存或恢复范围内的 L3 通过，独立数值 L2 仍有缺项。 |
| A | [InternVL2 分类预取修复](evidence/a-cls-mllm-prefetch-fixed-20261209.md) | 原例 `251685.0` 单张 RTX 4090 完成 L1/L3：62 次更新、337 个状态逐步到 62、checkpoint 50/62 的全部适配器变化、5 条推理、fallback 0。L2/L4 未授予，默认依赖及完整结构门禁未认证；不增加完整验收节点计数。 |
| A | [分类完整更新](evidence/a-cls-llm-prefetch-fixed-20261209.md)、[两步 LoRA SFT](evidence/a-lora-sft-minimal-state-20261209.md) | 原例 `251900.0`、`251923.0` 各在单张 RTX 4090 通过固定环境的 L1/L3：248/2 次更新、393/336 个状态、保存与 CUDA 推理证据完整、fallback 0。L2、默认 pin 和完整清单仍未完成，不增性能通过。 |
| A | [Nemotron](evidence/unit-review-20261206.md#nemotron)、[MiniMind2](evidence/a-minimind-existing-original-20261208.md)、[SDAR beta5/beta1](evidence/a-sdar-beta5-beta1-20261208.md) | Nemotron 的 CUDA L1 已计入。MiniMind2 在文档所列的私有资产解析与注册补全配置下通过原例。SDAR 通过两组配套算子性能对照，具体输入与门槛见证据。 |
| B | [ARC-c 语言模型评估](../docs/validation-b-eval-llm-original-cuda-20261208.md)、[InternVL2-2B 视觉模板](../docs/validation-b-internvl2-original-cuda-20261208.md)、[Qwen2.5 工具模板](../docs/validation-b-qwen25-tool-original-cuda-20261208.md) | 三个精确原例均有独立 PyTorch 与 Jittor 的单卡通过记录。本次补计三个 CUDA L1。 |
| B | [五个多模态处理器原例](evidence/unit-review-20261206.md) | 保留原始通过和设备证据。两项图片原例的同设备 CUDA 对照待核，音频和视频输出有差异。 |
| C | [top-k 四项](evidence/c-topk4-cuda-20261208.md)、[适配器切换](evidence/c-switching-l2-bf16-cuda-20261208.md)、[PEFT 与模型查找](evidence/c-peft-state-find-cuda-20261209.md)、[AdaLoRA、dtype 与 DoRA](evidence/c-peft-ada-dtype-dora-cuda-20261209.md) | 复用已登记 CUDA 原例及各自适用的数值、设备证据。其他已登记批次见[验证页单测汇总](../docs/validation.md#unit-tests)。 |

## D 组推理与量化

[六项限定阶段结果](evidence/d-original-gpu-six-20261209.md)登记BERT GPTQ、FP8、修复Reward GPTQ、两条MLLM与Qwen2流式。新Qwen2候选Step251620.12为单张RTX4090；其余结果复用。适用等级按原例/已明确质量预算核对，固定私有配置、旧失败、未测独立数值边界保留；完整清单仅计五项未缩原工作量的节点，Reward8,192块质量不外推默认32,768块；当前D仍有13个GPU标识未完成。

同日新增：[logprobs两条完整原函数](evidence/d-logprobs-original-cuda-20261209.md)，候选251643.4在单RTX4090完成2 passed；复用247332.0/247338.0。返回概率字段有效、fallback0，不授予独立概率对齐。D当前原工作量闭合7项、未完成11项，Reward默认32k仍未完成。

D full100: `tests/infer/test_infer.py::test_infer`, native247363.0 / candidate251668.3; CUDA L1 +1, D8/18 GPU scopes covered,10 remaining. [Evidence](evidence/d-plain-full100-original-cuda-20261209.md).

D SGLang original stream: native241827.0 / candidate251750.0; CUDA L1 +1, current D9/18GPU scopes covered,9remaining; no nonempty-content/numerical-parity claim. [Evidence](evidence/d-sglang-stream-original-cuda-20261209.md).

D SGLang pair: native241860.0/241859.0, candidate251808.0/.1; CUDA L1 +2, current D11/18GPU scopes covered,7remaining. [Evidence](evidence/d-sglang-pair-original-cuda-20261209.md).

D original NF4 export: native243388.0 / candidate251853.1; complete state restored, CUDA L1 +1, current D12/18GPU scopes covered,6remaining. [Evidence](evidence/d-vlm-nf4-original-cuda-20261209.md).

Original MaxMemory CUDA: native251944.0 / candidate251944.1, two visible GPUs, unchanged mapper/CLI, candidate fallback0; CUDA L1 +1. Current D13/18 GPU configurations covered,5remaining. [Evidence](evidence/d-maxmemory-original-cuda-20261209.md).

## C 组：最后一项 BF16 CUDA 验收

C组101条责任清单中33项适用GPU均完成适用验收，主机63项复用，5项官方跳过。BF16注入完整官方断言及146/146独立操作数通过。限定源码与历史失败边界：[BF16 CUDA L1/L2](evidence/c-bf16-injection-l2-cuda-20261209.md)。

D SGLang ARC原例：Native251964.0复用，候选252386.1单RTX4090完整295条、原参数和逐条输入身份已核，fallback0，CUDA L1 +1。准确率87.4576%/84.7458%差异保留，不授予质量等价。按seven-goals-20261209-r2，D现25条中20适用GPU，14项完整原范围功能闭合、6项GPU缺项，5CPU-only不补测。[证据](evidence/d-sglang-arc-original-cuda-20261209.md)。

D Audio/LLM原完整AWQ：Native252415.8/252218.0复用，候选253352.2/253362.1各单RTX4090，原8192/32768长度、256校准、全搜索、HF保存及1324/731完整状态核验通过，fallback0。仅原GPU导出功能CUDA L1 +2，不授予跨后端数值或质量L2。D16/20适用GPU完成，4项继续，5CPU-only暂停。[证据](evidence/d-awq-original-cuda-20261210.md)。

D VLM原完整AWQ：Native252219.0复用，候选253454.0单RTX4090完成原32768长度/256校准/3块/全搜索，1848次注意力、53396次CUDA伪量化、196线性层及1122项保存状态验证通过，fallback0。仅CUDA L1导出功能+1，跨后端644项张量SHA差异保留，不授数值/质量L2。D17/20适用GPU完成，3项L2继续，5CPU-only不补测。[证据](evidence/d-vlm-awq-original-cuda-20261210.md)。

D Reward原32768更新：Native251902.0/候选253822.0原32768/256、24层、144全长前向、531键和量化四组各120项导出功能通过，fallback0。新产物独立冻结500对254034.0质量仍FAIL：Native.714/候选.708，95%CI[-.028,.016]。旧8192通过保留，不重复增加L1或增加L2/完整节点，D17/20不变。[证据](evidence/d-reward-original32768-functional-quality-20261210.md)。
