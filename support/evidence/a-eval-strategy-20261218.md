# Qwen2-7B eval_strategy · CUDA L1

`tests/train/test_sft.py::test_eval_strategy` · MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA256 `ec4842aba0f418e9329802be7f67d0ad77c49f7223d0010fd2c93ec15306ddf3`

`Qwen/Qwen2-7B-Instruct` · `39693e977abe9d530648468641ad032a02ba93f7` · eval_strategy='no'

原例使用 Alpaca GPT4 中文和英文各 100 条（版本 `30822d2` 与 `98c70d6`），验证比例 0.01。两端各用一张 RTX 4090，训练后重载最后一个适配器进行推理。离线解析核验原资产，官方测试代码与断言保持不变。

| Step | 节点 | 环境 | 更新步数 | JUnit 秒数 | JUnit SHA256 |
|---|---|---|---:|---:|---|
| 274311.0 | cscg-qh04 | PyTorch 2.11.0+cu130 / Transformers 4.48.3 | 25 | 47.603 | `d66539bc2f0eca2daf0919ce87ad9de12dfdb5e56a381f5188b9f2379f17ec5b` |
| 275566.0 | cscg-qh04 | [Jittor](https://github.com/King-Wood-Shen/jittor/commit/f4302a8f1ba151e889bd257f713a2522d0d95c28) / Transformers 4.56.2 | 25 | 1774.859 | `2dcd379ce919ea742bcb93abe6e14f9a0715a1e3d839775492b3d6d9c960f25d` |

两个 Slurm 步骤均正常退出，JUnit 各通过 1 项，错误、失败和跳过均为 0。Jittor 官方运行器记录的后端回退为 0，运行前后 532 份 Swift 源码摘要一致。两端交互推理均答出 2，措辞有差异。候选由一个工作线程预取批次。此前 275470.0 在重载时显存不足。本轮离线解析器在同一进程重载前回收不可达的 Python 对象，释放未使用的 Jittor 显存，显存占用由 18,626 降到 666 MiB。本次仅登记功能流程，数值对齐、恢复和性能尚未验证。

| Step | 最后适配器 SHA256 | 运行日志 SHA256 |
|---|---|---|
| 274311.0 | `e90846b67eb5f8f85e519de3b8f709f8a3967895a506548f2410ed8985e2d348` | `04d62fa4ebf911b1f569674d452ea64eae21da377412ce7f3f113bc956f279d1` |
| 275566.0 | `9673f317f7844d122a5b0180df6610937bfda9147648f36620bb826c4158ace6` | `c700e5c0d51f6892c1ec6ac4aa62c384bb0f01b4330a462714416a8cf499d445` |

## 独立进程重载

`278321.0` 在 cscg-qh04 使用单张 RTX 4090（物理卡 3），两项检查合计 19 分 10 秒。使用同一 Jittor 版本 `f4302a8f1`，复用 `275566.0` 的第 5, 10, 15, 20, 25 步归档。每份核对 5 个文件哈希与训练步数，392 个适配器张量全部有限。每对相邻归档的全部张量均有变化。

独立进程加载第 25 步适配器，执行原测试最后一条推理语句。重载后对同一加法问题仍答 2，措辞不同。运行前后 532 个 Swift 文件哈希一致，后端回退为零。只验证适配器重载，未恢复优化器或续训，原 L1 不变。

回执 SHA-256 为 `30d07072849997b51e1a227c0ff683dafc862c62c1d708dbe4f217f6d2b27058`。
