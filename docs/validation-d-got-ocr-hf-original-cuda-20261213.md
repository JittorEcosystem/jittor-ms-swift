# GOT-OCR HF 原官方 CUDA 用例验收

MS-Swift `ff512877` 的 `tests/test_align/test_template/test_vision.py::test_got_ocr_hf` 在记录的 D 私有配置中通过原官方 L1 断言。原模型 `stepfun-ai/GOT-OCR-2.0-hf`、BF16、原 PNG、289 个输入 token、`max_tokens=128`、温度 0、重复惩罚 1、seed 42 和前 200 字符断言全部保留。用例与 helper 的 AST 和上游一致，仅调整当前 Swift 的导入入口。

| 记录 | 原生参考 | 候选 |
| --- | --- | --- |
| Step | `248066.0`，复用已有通过 | `260907.0`，`COMPLETED / 0:0` |
| 设备 | 1 张 RTX 4090 | qh04，1 张 RTX 4090 |
| JUnit | 1 passed，0 failed/error/skip | 1 passed，0 failed/error/skip |
| 原断言 | 前 200 字符完全匹配 | 前 200 字符完全匹配 |

候选 GPU UUID：`GPU-4b797e8c-3982-9b01-dc17-43d77960643c`。471 个模型参数均为 CUDA BF16，fallback 为 0。冻结语言层诊断证明输入 RMS、Q/K/V 和 RoPE cos/sin 与原生逐值一致；首 token 恢复为“简介”。诊断不计作全模型 L2 验收。

根因修复在新的 D 私有框架中完成：工厂正确处理隐式 meta 上下文，使 HF 在加载后恢复非持久 RoPE buffer；保留显式 CPU/CUDA、已有实张量和嵌套上下文语义。15 项 CPU 上下文对照、四种浮点 dtype 的叶子/梯度属性、线程隔离和真实 HF buffer 恢复均通过。此前已验证的 BF16 LayerNorm、线性计算、构造 dtype 和 CUDA13 链接修复保持；原 D 组 20/20 GPU 及 5 项 CPU/host 记录不变。

该结论限于记录的私有配置。原图的 uint8 抗锯齿 bicubic 缩放使用固定 Native Torch 2.13 的 CPU 桥接，记录 GPU_used=0；候选模型计算由 Jittor CUDA 执行。`channels_last_filters=False`，CUDA math 为 strict。未据此认证默认安装、全模型 L2、梯度/训练或 L4；耗时仅用于调度。

[结构化证据](../support/evidence/d-got-ocr-hf-original-cuda-20261213.json) · [源码与回放清单](../support/replay/D-got-ocr-hf-original-20261213/manifest.json) · [原断言独立审计](../support/replay/D-got-ocr-hf-original-20261213/evidence/candidate-260907/original-independent-acceptance-audit.json) · [原始 JUnit](../support/replay/D-got-ocr-hf-original-20261213/evidence/candidate-260907/original/jittor-junit.xml)

完整框架源码归档、模型权重、冻结诊断数组和编译缓存保留服务器，清单记录其 SHA；公开 11 份源码覆盖文件、实际执行入口、原始回执与审计器。回放需先恢复清单描述的完整源码和精确依赖/资产，不能把局部补丁视为默认框架已具备支持。原 OCR 路径不注入冻结诊断张量。
