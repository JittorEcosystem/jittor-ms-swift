# Qwen2-0.5B ZeRO-3 · 单卡模型恢复 · CUDA L1

`tests/train/test_sft.py::test_resume_only_model` · MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA256 `ec4842aba0f418e9329802be7f67d0ad77c49f7223d0010fd2c93ec15306ddf3`

`Qwen/Qwen2-0.5B` · `64c24a46f4b9bed1f6b918e328cd1e4554784ce7` · DeepSpeed 0.19.7 · world_size=1

每次训练均使用 Alpaca GPT4 中文和英文各 100 条（版本 30822d2 和 98c70d6）。原例先训练 5 步，仅保存模型，再从 checkpoint-5 加载模型和数据参数，第二段运行至第 10 步。两端均按摘要核验离线资产，保留原例与断言。

| Step | 节点和物理卡 | 环境 | JUnit 秒数 | JUnit SHA256 |
|---|---|---|---:|---|
| 273936.0 | cscg-qh04 · RTX 4090 × 1 (GPU 6) | PyTorch 2.11.0+cu130 / Transformers 4.48.3 | 114.795 | `8f14ef431a2852cea409224a28772b8b0c35bb9482e788fc84bcc39edd5d229b` |
| 276516.0 | cscg-qh04 · RTX 4090 × 1 (GPU 7) | [Jittor](https://github.com/King-Wood-Shen/jittor/commit/cecf217ae4cb758eccb120a3b624d90bb4e9fca4) / Transformers 4.56.2 | 1559.721 | `efb34714a7860bcb885439bd615aa6ce6230965b4ceb03bfc08ca23d41e8ee57` |

两个计算 Step 均正常退出，各通过 1 项，无失败、错误或跳过。候选运行前后 532 份源文件摘要一致，后端回退为零。两端均提示没有完整的 DeepSpeed 检查点，符合原例的 save_only_model 和 resume_only_model 设置。候选数据预取使用工作线程。

| Step | checkpoint-5 · adapter_model SHA256 | checkpoint-10 · adapter_model SHA256 |
|---|---|---|
| 273936.0 | `1b1a656c0f386c1531e3a4d2a6d0e381ad27a0893a490bd9825ca2bdf3b79998` | `6dc1ab31e11fa1cd48a0d614b72627f79898f6be7e653afd75d8e8947eaa17ea` |
| 276516.0 | `e27b0d2e684032aaa204135356a8b8a8046be091806ac8b74dfe8cd7f0a2fb07` | `175c7c376a165ba97d0696b836e2931db02e30f421b04c4719048ebccb64cab9` |

第二段末步损失为 1.52966442 和 1.55543518，梯度范数为 0.46495275 和 2.08549587，仅登记 CUDA L1。分片诊断 276443.0 单列。276516.1 至 .8 为零卡监控与归档，其中 .5 在第二段日志生成前读取失败。

## 294286.0

294286.0 在 cscg-qh09 物理卡 2（单张 RTX 4090）运行 791 秒。Jittor d6e84d37a 将 cuDNN 注意力能力探测改为使用零张量。与 292811.0 相比，首微批结束后的 CUDA 随机数偏移从 2816 降至 768，与原生 292225.0 的下一批起点一致。首轮和重算的 168 处 dropout 随机数区间逐一相同。候选后端回退为零，首微批损失仍为 0.335714，原生为 0.336712。完整梯度和更新仍待核验。

receipt.json SHA-256 `06abf356d668f1f45fade6eac13aa3e761d3bcf656fea6f5ce90e195daa884f6`
