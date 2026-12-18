# gemma-3-1b-it 独立配置验收

`tests/test_align/test_template/test_llm.py::test_gemma3` · [ece4bfbc0](https://github.com/King-Wood-Shen/jittor/commit/ece4bfbc079a8f5e2b2c6b0b827ae1625b115234) · [JSON](f-astra3-gemma3-llm-profile-20261219.json)

原生 247822.0 与 Jittor 278070.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端共用模型快照，Jittor 端 Transformers 版本为 4.56.2。Jittor 采样显存峰值为 2,446 MiB，回退 0 次。

默认与 Jinja 模板各完成两轮推理，第二轮回复逐字一致，满足官方原断言。278036.0 复用同一输入和权重，第 23 层归一化的平方均值出现两种结果。设置 `cuda_thread_num=1024` 和 `use_shared_reduce=2` 后，278043.0 连续 32 次的平方均值与归一化输出各只有一个哈希。官方节点在即时执行并关闭可选 FlashAttention 的配置上使用这两个编译选项，热缓存运行 158.98 秒。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。
