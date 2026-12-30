# Qwen2-7B 训练中的生成评估 · CUDA L1

`tests/train/test_sft.py::test_predict_with_generate` 使用固定 MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，原文件 SHA256 `ec4842aba0f418e9329802be7f67d0ad77c49f7223d0010fd2c93ec15306ddf3`。离线解析按摘要核对 `Qwen/Qwen2-7B-Instruct` revision `39693e977abe9d530648468641ad032a02ba93f7` 和 Alpaca GPT4 英文数据 `98c70d6`。保留 400 条样本、0.01 验证比例、packing、长度 512、FlashAttention、批量 2、梯度累积 4 和原断言。

原生 `274394.0` 与候选 `275414.0` 在 qh04 各分配一张 RTX 4090。Slurm 设备隔离下，原脚本设置 0,1 后仍只看到一张卡。JUnit 两端各 1 通过、0 失败、0 错误、0 跳过。原生 PyTorch 2.11.0+cu130 和 FlashAttention 2.8.3 完成 16 步，pytest 用时 87.140 秒，JUnit SHA256 `49356bceba8bee0eeb5d12ebba2564c73b50497a9cd87e503e96b676e6b688b7`。候选 Jittor 2.0.2 和 Transformers 4.56.2 完成 17 步及 4 轮生成评估，pytest 用时 2517.245 秒，JUnit SHA256 `a3eba0799cd53991c8d28f4194ea1f5d2a13367cb2bb2dcb7e05e050fdcfd845`。

候选私有配方标识 `e756bae2c` 对应转置与步幅改动，实跑归档含 `1514f4c1a` 基线的裁剪及算子注册改动，3,475 个跟踪文件逐一匹配[组合提交 459e89c13](https://github.com/King-Wood-Shen/jittor/commit/459e89c137e82ba0beb811d1e633e97b9b94769b)。使用真实 FlashAttention CUDA 扩展，auto_flush_ops 和 async_flush_ops 均为 0。保留数据加载器线程预取和 jieba 依赖弃用警告。

**外层作业退出 124。** 超时前官方运行器已写入 setup、call、teardown 全通过和退出码 0，前后 532 份源码摘要一致，回退计数均为 0。官方报告 SHA256 `8c02337b7fb2bf084a61e33b0aa275a0441971e0a49938eb972ad04ce2b02a84`，独立回执 SHA256 `c8cf24949094c990ea98c8063bf8891cd0a48e8bdf758631a3624e19dd0c4d6c`。Slurm 将该 Step 记为失败，未生成最终输出清单。已独立核对第 5、10、15 步归档，未核验第 17 步权重。仅记录已完成的官方 API 功能，训练步数不同，不授 L2、L3、性能、默认配置或完整验收。

## 独立 CUDA 状态读回

Step `278353.0` 在 cscg-qh04 使用单张 RTX 4090（物理卡 6），耗时 00:06:47。Jittor `e158a7fdc` 复用第 5, 10, 15 步归档。每份校验 11 个文件的哈希，按归档顺序重建 392 个 CUDA 参数，读回 AdamW 的 784 个动量张量，核对设备、类型、有限值和数值。优化器步数、调度器计数和两组学习率一致。回退计数为零。

相邻归档间所有适配器张量均有更新。未验证第 17 步，也未恢复随机状态。仅检查保存状态，未验证参数名与优化器槽位的映射、调度公式或完整模型续训。原验收等级不变。

回执 SHA-256

- `checkpoint-5.json`  `c57ac58015da251de08f29e60cf0bbe506a31053aae93a98dd848f1128528911`
- `checkpoint-10.json`  `27b4fbd5f109cb441881c4005c52162365e81c44a03be7f4486f3d6a031a5278`
- `checkpoint-15.json`  `103b9a179710e4447734aae985166c044a71da6df4e124f350d7222d844aa46e`

## Transformers 4.56.2 训练检查点对照

279225.0 在 cscg-qh04 单张 RTX 4090 上运行 176 秒，采集 PEFT 0.17.1、Accelerate 1.10.1 下的原生训练结果。复用 275414.0 候选归档。两端均达到第 17 步。第 5、10、15 步的提示与标签全部一致，回复全文分别匹配 2/4、3/4、4/4。第 15 步的预测文件 SHA-256 相同。未留存候选第 17 步归档。

各检查点的 392 个适配器张量名称、形状、类型和零值位置一致，数值均有限。每个张量均有差异。相对误差为差向量二范数除以原生适配器二范数。初值、批次顺序和梯度尚未核对，训练 L2 仍待验收。

| 步数 | 相对误差 | 最大绝对差 |
|---:|---:|---:|
| 5 | 0.00555863 | 0.00086463 |
| 10 | 0.00618532 | 0.00118360 |
| 15 | 0.00630941 | 0.00122340 |

SHA-256 (`receipt.json`) `72eadf4a02acfceafe2cef48d47019e5179a2efa671accd5e90814ed87096ace`
