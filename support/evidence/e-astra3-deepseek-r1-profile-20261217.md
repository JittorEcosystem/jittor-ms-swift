# DeepSeek-R1-Distill 修复配置验收

`tests/test_align/test_template/test_llm.py::test_deepseek_r1_distill` · `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` · [94d6e214](https://github.com/King-Wood-Shen/ms-swift/commit/94d6e214780fc87483203d66a5541e1ce52aabaf)

Jittor 在 cscg-qh09 单张 RTX 4090 上通过 Step 274291.0。默认和 Jinja 模板各执行两轮，第二轮回复相等。官方测试文件、种子 42、温度 0 和 128 token 上限保持不变。插件提供主入口导入和经哈希校验的离线资产。执行前后核验 532 个 Swift 文件，仅 `swift/template/base.py` 与 ff512877 不同。回退计数始终为 0。

273882.1 因离线插件记录的源码哈希过期而中断。更正后，273956.0 的 Jinja 历史多出两个换行，第二轮回复不等。本次仅去除 DeepSeek R1 历史中思考块后的前导换行。

[原测试回执](e-astra3-deepseek-r1-profile-20261217.json)中 249432.0 使用另一源码树，仅作历史参考。[数值对照](deepseek-r1-distill-327121.json)使用 306558.0 在 qh10 独立运行的 PyTorch 原生阶段。原生阶段完成断言并保存全部分数，随后旧候选分数超差，因此整个作业仍记失败。补验前核对了原生归档及每个数组的摘要、形状和有限性。

327121.0 在 qh07 单张 RTX 4090 上仅补候选数值对照，使用同一份 10 文件检查点、修复模板、Transformers 4.56.2 和 BF16。严格数学配置下，SDPA 命中 Jittor 官方 FlashAttention 8,680 次，无回退。340 项参数及缓冲区一致。两种模板各执行两轮，分别产生 27、128、27、128 步，输入和回复相同。两端都回应问候，第二轮均指出未收到实际图片并在原长度上限停止。每步比较最后位置的 151,936 个分数。全部 47,100,160 项有限，沿用绝对及相对容差各 0.01，最大绝对误差 0。

仅登记修复配置的模板功能和 L2。此例不训练，无恢复或性能要求。候选补验共 82 秒，未据此比较速度。
