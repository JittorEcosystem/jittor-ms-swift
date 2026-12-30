# Liger · Qwen2.5-7B-Instruct · DDP · CUDA L1

`tests/train/test_liger.py::test_sft` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA256 `9200f5362d60afcbef92022bceb7d2ecb40e2c6ba55513e3e38954c8c2c8552f`

`Qwen/Qwen2.5-7B-Instruct` · 15 · 15,242,807,272 B · `swift/self-cognition#200`

两端在 cscg-qh04 各使用两张 RTX 4090。两个进程执行同一原例，启用 Liger，每卡批量 2，梯度累积 2 步，共 1 轮。每份 JUnit 记录 1 项通过，无失败、错误或跳过。

| Step | 物理卡 | 进程 | JUnit 秒数 | JUnit SHA256 |
|---|---|---|---:|---|
| 251037.0 | 0,1 | 0 | 59.622 | `e34c9773823ba8bbe419389c7c97f18cc07290fa3c53ab4b02d41c9f068345d2` |
| 251037.0 | 0,1 | 1 | 59.620 | `f9c1a3547426b18e94d10e28ab2abc26d9c72920c66ae5c524744ef11b562526` |
| 276787.0 | 1,4 | 0 | 1006.124 | `746531d39edb7a0651e951aaa16e30689ad5ed3cbc2baf54bd2f226ec57fd227` |
| 276787.0 | 1,4 | 1 | 1005.969 | `5b83cd3239bc0af086673fbc0cc8a2a226bd43205bcab7545487bf84d1c42d52` |

[Jittor fea727d6a](https://github.com/King-Wood-Shen/jittor/commit/fea727d6a351852de61574de861516ffae68dd1a) · Liger Kernel 0.6.5 · Triton 3.6.0

候选在非重入式重算期间同步外部 CUDA 操作数。两进程后端回退均为零。观察脚本在推理前调用 Python 和 Jittor 垃圾回收，释放已不可达的训练状态，核对原推理入口接收的适配器来自训练返回的第 25 步检查点。末次记录的梯度范数为 2.337956428527832。392 个适配器张量均为有限值，196 个 LoRA B 矩阵全部含非零值。两卡采样峰值分别为 23979 和 23221 MiB。

进程 0 收集到唯一一条验证回复（生成 39 个 token），进程 1 返回空列表。兼容层提示使用工作线程预取数据。原生有 NCCL 退出清理警告，候选按原数据量重复采样并产生警告。原生回执缺少数值对照所需的训练轨迹和留存检查点，仅登记功能通过。

- `adapter_model.safetensors` SHA256 `153b667a45b5b5aa3d3cd4ee8913395056d3d2b14f77fe61ff659758023005b7`
- `self_cognition.jsonl` SHA256 `e7b66784f02361cfa0ad4635dae12c0f810d197c22ac89a4b7837195dc4b7b23`
- `raw.log` SHA256 `67413a48ca3e9fd1b89aa137dcc70a40d92ddd83dc4d078463f27e919fa47e63`

## 独立 CUDA 状态读回

Step `278355.0` 在 cscg-qh04 使用单张 RTX 4090（物理卡 6），耗时 00:07:04。Jittor `e158a7fdc` 复用第 25 步归档。每份校验 11 个文件的哈希，按归档顺序重建 392 个 CUDA 参数，读回 AdamW 的 784 个动量张量，核对设备、类型、有限值和数值。优化器步数、调度器计数和两组学习率一致。回退计数为零。

两个进程各有两份 CUDA 随机状态。逐份映射到逻辑卡 0，核对 Python、NumPy、CPU 和 CUDA 状态，重复恢复后 32 个 CUDA 随机数逐字节一致。未验证分布式续训。仅检查保存状态，未验证参数名与优化器槽位的映射、调度公式或完整模型续训。原验收等级不变。

回执 SHA-256

- `checkpoint-25.json`  `5445da53585b0c4ba546a1d3cf079e2cb70d0899a2380b4cc3eb0d0cd7faf09f`
- `rng.json`  `5fcd9d6fdaf0a2a88c131cf021f64178179a74502a94578cce9537beb326e808`

## 共享适配器的固定前缀对照

`tests/train/test_liger.py::test_sft` · 上游 `ff512877`。原生 287366.0 与 Jittor d4629a74c 的 291564.0 均使用 Qwen2.5-7B-Instruct 修订 16c17498、同一份 checkpoint-25 适配器、BF16 和数学 SDPA。候选在 cscg-qh06 的一张 RTX 4090 上用时 799 秒。固定 69 个输入词元后，36 处中间张量和 39 × 152,064 个分数全部逐值一致，最高分词元和零值位置一致，后端回退为零。两端各有 33 个位置的最高分词元与历史采样结果一致。此对照仅验证固定前缀推理，未验证自由采样或独立双端分布式训练的数值一致性，验收等级不变。

- 291564.0 report.json SHA-256 `0b6515f5e4744970f6d1fbeb39fee457c027c32a96ad814696ad44fa0fd2f7a5`
- 287366.0 / 291564.0 scores (.npy) SHA-256 `66fd08a71d23b287349559f720c7743243ee0391a14cb0347acd631c7839d0f4`

## 固定概率下的单次抽样

292841.0 在 cscg-qh04 的一张 RTX 4090（物理卡 4）上用时 411 秒。复用上述固定前缀的分数，由原生 Transformers 4.56.2 按基础模型配置生成一份 FP32 概率矩阵。原生和 Jittor d4629a74c 从种子 42、偏移 0 开始，每行各抽取一个词元。39 个词元和含初态在内的 40 个随机数状态全部一致，末偏移为 156，候选零回退。两端均有 4 个位置与历史生成不同。这里没有把抽样结果送回下一轮推理，不能据此判定自由生成或训练数值一致。

- native.json SHA-256 `29ef9f05e309cd007e844ed994d47f90deddc33f44e177780407268ece2e5eb1`
- candidate.json SHA-256 `691ee87bf3e877452221b62d77bfeda165b06e0298cf7de8b1d66b9591789e4f`
- probs.npy SHA-256 `b97c8dc1cd6d559c76b59199904a4ad7d6ac1bdac392510f69a94efa0109636d`
