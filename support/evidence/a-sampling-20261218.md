# Llama 3.1 8B · test_sampling · CUDA L1

`tests/train/test_sample.py::test_sampling` · MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA256 `52b654890c598d09a7e516426b45800f7156e32f17fbf9373cf02e21fd2d5bba`

`LLM-Research/Meta-Llama-3.1-8B-Instruct` · `359efdbb8af05b788a4ad4185215c6b8caa9052c` · `AI-ModelScope/alpaca-gpt4-data-zh#5` · `30822d2`

原例使用 Transformers 采样器，每条输入请求 5 个返回序列。两端均核验 15 个模型文件和中文数据，使用 Transformers 4.56.2，在 qh04 各用一张 RTX 4090，完成采样索引 0 至 4 并写出 JSONL。测试代码及断言保持不变。

| Step | 环境 | JUnit 秒数 | JUnit SHA256 | JSONL SHA256 |
|---|---|---:|---|---|
| 275601.0 | PyTorch 2.11.0+cu130 | 99.614 | `e4aae9fd227dbed973265db91dfd0b51e7a9a6c092609c7075b50a44368510ac` | `e8f1c3137130da36594846fed870660e91991a54ef97da9f97bfcf5b3fa1990b` |
| 275669.0 | [Jittor](https://github.com/King-Wood-Shen/jittor/commit/0fd619188d0beb30150695b7826ea88a9d10ecbf) | 320.179 | `fe157cf089c9e1a0cbc7a5c50b9c1d0b1ff5ef23201aebb32d47fdf20d4ba2d4` | `0fb9dfad1ab16991720f32553e62d090ea174e6d2f04d25f9e97d5a811feacd1` |

两个采样进程均返回 0，JUnit 各通过 1 项，无跳过、失败或错误。候选官方运行器只收集本节点，准备、调用和清理全部通过，后端零回退，运行前后 532 份 Swift 源码摘要一致。原生步骤 275601.0 正常退出。候选步骤 275669.0 的总退出码为 1，前一个独立进程 test_llama3 在 1,050 秒时超时。采样进程使用独立工作目录和报告。本条仅登记采样功能。输出摘要有差异，数值对齐、输出质量与性能尚未验证。
