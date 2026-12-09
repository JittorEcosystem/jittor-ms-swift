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
