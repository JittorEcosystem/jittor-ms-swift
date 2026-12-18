# 七组官方单测同步记录

固定上游 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`。下表 CUDA L1 步骤均在 RTX 4090 上运行，Jittor 退出码为 0:0。Florence 覆盖文字和图像推理，评估行覆盖原评估流程，五项 Agent 模板覆盖各自原始调用和断言。独立数值、扩展任务质量和性能仍需各自证据。

| 组别 | 官方 pytest 节点 | 原生 PyTorch Step | Jittor Step | 每次 GPU 数 |
|---|---|---|---|---:|
| F | `tests/test_align/test_template/test_vision.py::test_florence` | `247710.0` | `247992.0` | 1 |
| G | `tests/eval/test_eval.py::test_eval_native` | `236228.0` | `236371.0` | 1 |
| G | `tests/test_align/test_template/test_agent.py::test_qwen_zh` | `247843.0` | `247909.1` | 1 |
| G | `tests/test_align/test_template/test_agent.py::test_qwen_zh_parallel` | `248143.0` | `248426.1` | 1 |
| G | `tests/test_align/test_template/test_agent.py::test_react_en` | `249423.0` | `249480.1` | 1 |
| G | `tests/test_align/test_template/test_agent.py::test_react_zh` | `248448.0` | `248497.1` | 1 |
| G | `tests/test_align/test_template/test_agent.py::test_toolbench` | `249494.0` | `249517.1` | 1 |

## 其他已核对结果

| 组别 | 本轮记录 |
|---|---|
| A | 分类与两步 LoRA 的 L1/L3 已发布。分类原生自重放 `252190.0` 验证了参考端可复现，Jittor L2 仍待核。 |
| B | Transformers 批量、系统提示及流式用例共用的诊断 `252181` 数值比较未通过，保留已有原例阶段。 |
| C | 原责任范围 GPU 33/33 已登记。新接的两步 LoRA 和最小预训练 L2 需要匹配初始参数、原批次与 dropout 证据。 |
| D | 复用已发布的十三项完整 CUDA 验收。Reward 评分 `252037.0` 的 L2 置信区间下界为 −0.02005，低于原门槛 −0.02。 |
| E | DeepSeek R1、GKD multi-turn、两项 KTO 和 Liger SFT GPU 原例见[验收台账](../unit-acceptance-ledger-20261209.md)。这些原例记录尚不能补计 Jittor CUDA。GKD SeqKD `251097` 失败。 |
| F | Janus 和 LLaVA-OneVision 已有 Jittor CUDA L1，Florence 本批补录。Step-Audio 和 MiniCPM 的原生记录保留，MiniCPM 和 GOT-OCR 最近的 Jittor 诊断未通过。 |
| G | 复用已发布的 CLI 与 Jinja CLI 原例。App 启动与仅原生评估记录沿用原范围，多模态评估仍有 Jittor 缺项。 |

已完整验收的历史 B 组 ARC-c 用例按当前分工归 G，整库只计一次。原始日志、模型和内部路径留存仓外。

## E 组原例执行台账

下表列出 E 组归档的原例通过回执。待核字段包括运行时后端与各原例尚适用的其他阶段。此表记录执行范围，暂无新增 Jittor CUDA L1 或完整验收计数。

| 官方 pytest 节点 | 原例 Step |
|---|---|
| `tests/test_align/test_template/test_llm.py::test_deepseek_r1_distill` | `249432.0` |
| `tests/test_align/test_template/test_llm.py::test_ernie` | `248023.0` |
| `tests/test_align/test_template/test_llm.py::test_gemma3` | `247822.0` |
| `tests/test_align/test_template/test_llm.py::test_glm_edge` | `247863.0` |
| `tests/test_align/test_template/test_llm.py::test_internlm2` | `249293.0` |
| `tests/test_align/test_template/test_llm.py::test_megrez` | `249347.0` |
| `tests/test_align/test_template/test_llm.py::test_minicpm` | `247885.0` |
| `tests/test_align/test_template/test_llm.py::test_minicpm5` | `247858.0` |
| `tests/test_align/test_template/test_llm.py::test_phi4_mini` | `247748.0` |
| `tests/test_align/test_template/test_llm.py::test_yi_coder` | `247990.0` |
| `tests/test_align/test_template/test_llm.py::test_youtu_llm` | `249096.0` |
| `tests/train/test_gkd.py::test_multi_turn` | `248405.0` |
| `tests/train/test_kto.py::test_llm` | `251356.0` |
| `tests/train/test_kto.py::test_mllm` | `250949.0` |
| `tests/train/test_liger.py::test_sft` | `251037.0` |
| `tests/train/test_multilabel.py::test_reg_llm` | `248479.0` |
| `tests/train/test_multilabel.py::test_reg_mllm` | `248456.0` |
| `tests/train/test_ppo.py::test_rm` | `248799.0` |

<a id="dec10-efg"></a>

## 12 月 10 日补录

以下 GPU 步骤均各分配一张 RTX 4090，官方 pytest 原例各通过 1 项。

| 组别 | 官方用例 | Step | 验收范围 |
|---|---|---|---|
| F | `tests/test_align/test_template/test_video.py::test_qwen2_vl` | 原生 `253497.0`、Jittor `253552.0` | TorchCodec 使用匹配的 FFmpeg 库。Jittor 修复零维 repeat 参数转换后，复用原视频、24 帧上限和 128 token 原断言。原例所需的 GPU 阶段均通过，计入完整验收。 |
| G | `tests/test_align/test_vllm_vlm.py::test_qwen2_vl` | `253736.0`，独立参考 `253717.0` | vLLM 原例通过。与参考匹配 754 个输入及 64 个生成 token ID。此前 `253713.0` 文本断言失败，差异原因仍待确认。记录为该次 vLLM 引擎原例通过。 |
| G | `tests/test_align/test_lmdeploy_vlm.py::test_qwen2_vl` | `253711.0` | 先关闭直接调用的 pipeline，再创建 Swift 引擎。两条推理路径和相等断言保留，LMDeploy 选用 PyTorch 引擎。本次登记引擎原例通过。 |

G 组两项的证据限定于上述引擎执行范围，未增加 Jittor CUDA 计数。E 组 Llama 3.2 vLLM 原例 `253777.0` 在一张 RTX 4090 上通过，后端为 PyTorch 2.8 / CUDA 12.8 / vLLM 0.11，归入原生引擎记录。Skywork `253805.0` 记录为诊断，TeleChat2 `254055.0` 因 tokenizer 缺少 `user_token_id` 退出。

<a id="dec11-update"></a>

## 12 月 11 日补录

| 组别 | 官方用例 | Step 与范围 |
|---|---|---|
| B | `tests/test_align/test_template/test_vision.py::test_internvl2_phi3` | `254338.1`、`254338.2` 的 Embedding 定向检查通过。修复后的整模型原例 `254377.0` 的 JUnit 1 项通过。均为单卡作业。复用并更新既有 L1 证据，整模型 L2 仍待对照。 |
| F | `tests/test_align/test_template/test_video.py::test_ovis2_5` | 原生 `254041.0`、Jittor `254419.0` 各用一张 RTX 4090，原例均通过。按已验证配置登记完整验收。 |
| F | `tests/test_align/test_template/test_vision.py::test_mineru2_5_pro` | 原生 `254376.0`、Jittor `254381.0` 各用一张 RTX 4090，原例均通过。按已验证配置登记完整验收。 |
| G | `tests/eval/test_eval.py::test_eval_mllm` | Jittor `254758.0` 使用一张 RTX 4090，原定 RealWorldQA 10/10 样本实际运行，共生成 85 个 token，无 worker 异常，JUnit 1 项通过。复用原生 `250619.0`。本轮登记原例功能 CUDA L1。 |

上表五个 Agent 节点已纳入[原例范围复核](g-agent-l1-20261217.md)。

E 组新增 [Hunyuan-4B 双模板验收](e-hunyuan4b-20261217.md)。

G 组新增 [Youtu 原例工具调用验收](g-youtu-20261217.md)。

G 组新增 [Qwen/Qwen2-VL-7B-Instruct 启动验收](g-app-mllm-20261217.md)。

G 组新增 [Qwen/Qwen2-Audio-7B-Instruct 启动验收](g-app-audio-20261217.md)。

E 组新增 [01ai/Yi-6B-Chat 模板验收](e-astra2-yi6b-20261217.md)。

E 组新增 [allenai/OLMoE-1B-7B-0924-Instruct 模板验收](e-astra2-olmoe-20261217.md)。

E 组完成双模板原断言验收 [test_megrez](e-megrez-l1-20261217.md)（步骤 275355.0）。

E 组完成双模板原断言验收 [test_deepseek_prover_v2](e-prover-v2-l1-20261217.md)（步骤 275356.0）。
