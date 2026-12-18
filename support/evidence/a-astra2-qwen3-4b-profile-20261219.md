# Qwen3-4B 双模板贪心生成

[English](a-astra2-qwen3-4b-profile-20261219.en.md) · [核验数据](a-astra2-qwen3-4b-profile-20261219.json)

修复配置通过 [MS-Swift ff512877 的 test_qwen3](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py#L47-L52) 的 L1 和 L2。测试没有训练或性能断言，L3、L4 不适用。此结果单列，不增加默认安装的通过数。输入中的 `<image>` 是纯文本标记。

两端在 cscg-qh04 同一张 RTX 4090 上分时运行，均使用 Transformers 4.56.2、BF16 和 Qwen/Qwen3-4B 修订版 `2c54d5a`。原生 Torch 2.11.0+cu130 对照来自 [257281.0](a-qwen3-greedy-reference-20261212.md)，已与 253416.0 的无观测输出核对。旧作业因旧候选比较失败而退出 21。本次只读取其已归档的原生结果。

278082.0 使用 Jittor `1a4528f8c` 和 FlashAttention `060c9188`。无前向钩子及逐步观测两次执行均通过原始 Swift/Jinja 响应相等断言，回退为零。两种模式均保留生成函数签名，核实 Swift 传入 `use_model_defaults=False`，四路实际生成模式均为贪心。旧观测器漏传该参数，排除 257115.0 和 278047.0。

三组完整生成序列一致。四路分别生成 10、67、10、67 个 token。154 个相同前缀下的实际输入一致，每步 151,936 个 BF16 输出逐位相同。399 个参数和 1 个缓冲区均通过原比较器。原比较器沿用历史合同的源码字段，实际候选版本以本次安装路径及扩展哈希为准。
