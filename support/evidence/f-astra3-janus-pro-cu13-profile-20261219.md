# Janus-Pro-7B 独立配置验收

`tests/test_align/test_template/test_vision.py::test_deepseek_janus` · [0bbd4a6df](https://github.com/King-Wood-Shen/jittor/commit/0bbd4a6df5eba30ec5ebd9acf9883808424f4898) · [JSON](f-astra3-janus-pro-cu13-profile-20261219.json)

原生 278103.0 与 Jittor 278399.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.46.3。Jittor 采样显存峰值为 15,282 MiB，回退 0 次。

沿用官方 Janus-Pro-7B 图像、提示和全文断言，两端使用数学 SDPA。Jittor 使用独立 CUDA 13.0 工具链及 cuBLASLt 13.1.1。首层 QKV 固定输入对照 278364.0 中，cuBLASLt 12.2.5 与原生相差 490024 项，13.1.1 逐元素相同。278394.0 在 Jittor 复核三次均一致。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 复核

[候选快照核验](janus7-278399.json)与原生的 14 个文件及版本一致。原生 qh15 的启动脚本校验 ff512877，候选 qh04 运行前后 532 个 Swift 文件匹配固定版。两端均独立核验测试脚本、原图及 Janus 1daa72fa 依赖，使用单卡数学 SDPA。两份原始日志均命中 114 字符全文。仅验收 7B 看图描述一次，不含 1B 交互或图像生成。保留独立探针和历史失败，未取得最终配置完整逐层分数，不计模型 L2、训练或性能。
