# Qwen3-4B · CUDA L1 / L2

`tests/test_align/test_template/test_llm.py::test_qwen3` · `ff512877` · [257281.0 / 278082.0](a-astra2-qwen3-4b-profile-20261219.md) · [46bc11d](https://github.com/JittorEcosystem/jittor-ms-swift/tree/46bc11d206bc2ab3e1f99ffa0f0083279f67f186/tools/unit_cuda_mac2/qwen3) · [JSON](cuda-unit-313154.json)

313154.0 · cscg-qh17 · 1 × RTX 4090 · 00:06:31 · 0:0

本次验收限于 BF16 修复配置，使用 Transformers 4.56.2 和模型修订版 2c54d5a。L3、L4 不适用。257281.0 的原生 JUnit 通过，该步骤因早期候选比较失败退出 21。278082.0 的候选在有、无观测时均通过原始 Swift/Jinja 断言且零回退。依据安装路径和扩展证据，实际使用 Jittor 1a4528f8c 和 FlashAttention 060c9188。旧比较器沿用了另一份合同的版本字段。

独立复核了 18 份归档和 14 份模型文件。399 个参数签名、生成序列、对应前缀和 154 步的 23,398,144 个有限分数均完全一致。唯一的 FP32 缓冲区仅 inv_freq[37] 相差 2.9103830456733704e-11。新步骤单独验证旋转编码模块。从模型配置使用 SLEEF 计算 FP32 幂后，频率摘要与原生相同。修复前后在 CUDA 上对位置 0 至 102 逐项比较，13,184 个 BF16 正弦值及同样数量的余弦值均相同，零回退。仅据此复用已记录的生成结果，本次没有重新执行端到端测试，也不覆盖默认安装。
