# 全参数 SFT 单步更新和保存 · CUDA L3

[tests/train/test_sft.py::test_full_sft_minimal](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

复用 L1 原生 `190689.86` 与 Jittor `190689.87`。本次仅补单步状态证据。Slurm `274341.0` 使用一张 RTX 4090，CUDA UUID 与分配一致。Jittor `aa853acb2b2da8995dae10edcd6cf6195bd5ab5d` 在原文件和原断言下通过 1/1，pytest 用时 547.81 秒。DataLoader 提示兼容层用一个线程预取数据。

- `Qwen/Qwen2-0.5B` 修订 `64c24a46f4b9bed1f6b918e328cd1e4554784ce7`，`AI-ModelScope/alpaca-gpt4-data-zh#20`。批量和梯度累积均为 1。输入、标签和掩码形状均为 `[1, 362]`，位于 `cuda:0`。
- BF16 全参 494,032,768 个元素。损失 1.8702369928359985。290 个参数张量都有梯度，AdamW 在学习率 1e-5 下更新一次，242 个张量的内容发生变化。988,065,536 个矩元素在 CUDA 上，回退计数 0 → 0。
- `checkpoint-1` 全部 16 个文件与归档哈希一致。290 个保存张量与内存模型一致，`lm_head.weight` 与词嵌入共享。优化器、调度器和随机数状态无损读回。归档共 4,956,611,613 字节。
- 验收范围仅为原例的一步训练和保存。未验证恢复训练、独立双端数值一致性或性能，不新增 L1、L2、L4 或完整验收。

| SHA-256 | |
|---|---|
| `test_sft.py` | `ec4842aba0f418e9329802be7f67d0ad77c49f7223d0010fd2c93ec15306ddf3` |
| `observer` | `99fec69a34173a50b5cc27e935bc60bd830a8fef16fdec91411be23590968c40` |
| `state-acceptance.json` | `49ed866b9b91f8fdac6b7210e36a965ed52127ea92bea55ff9e44255cfb531f5` |
| `raw-preservation.json` | `1ece1881fd7e6386bdcb447ffdfdeff7b5ed536d355e7ec076882f536880a5c9` |
| `junit.xml` | `174bb81e2c09b415e04fe584d4185c0869d127f1785c600a88920032130cc101` |
| `model.safetensors` | `1c6792273f05886ab02320e28601b7d0d28b80df9e393925f3213563a1e236c3` |
| `optimizer.pt` | `9616e9dae44a3ec27863d9ee8e3bf11b1cf7be8c9e42e210226e89d8645189c6` |
| `rng_state.pth` | `f238e01684cd1060c0c9d055e20076853f0b2c52891b029b9a0e17b9e734db19` |
| `scheduler.pt` | `2a520226185d4511a241bacffdf24ee10cf3482f8e03ac8ac377d068ba8569e7` |

## 同批单步训练对照

PyTorch 281215.0（28 秒）和 [Jittor eb4c0ff26](https://github.com/King-Wood-Shen/jittor/commit/eb4c0ff26559412b7cda10f5a35c0dab76495c10) 281219.0（1541 秒）在 cscg-qh04 各用一张 RTX 4090。两端保留原训练参数，使用 Transformers 4.56.2、BF16 完整归约及显式 cuBLAS，原生注意力限定为 cuDNN。281217.0 核对首批并保存后在训练前停止。候选在回放前自行取得的批次已经匹配。新对照共 140 个词元，93 个目标，与历史 L3 的 362 词元批次不同。初始 290 个参数及缓冲区全部匹配。

损失分别为 0.991164 和 0.999296。词元准确率为 70/93 和 69/93。绝对与相对容差均为 0.01，14281984 个分数中有 6548818 个超差，494032768 个梯度值中有 6501 个超差。梯度相对误差为 9.05%，最大绝对差为 0.48828125，零值位置相差 56 处。更新后参数均在容差内，最大绝对差 0.000030517578125。候选后端回退为零，训练 L2 未通过。

SHA-256 (281215.0 / 281217.0 / 281219.0) `bd8b8120b780a663d9036983a58d7335e073447fb48c001a81ca6b4614718a60` / `ad44c317141adf0ce8565020d404c1a60ec4b6e53f45933518a9aefc7c1b0d91` / `d4f6ca68e86ec783d239c0dd4cd370109f90a4e2bfa9714f8a0b6a9bc5169407`

## 首层偏置与归约

以下步骤在 cscg-qh04 各用一张 RTX 4090。281262.0 复用 140 词元批次，在无梯度模式下核对 24 层。首层归一化与 Q 投影完全相同，K、V 分别有 1804 和 6695 个值不同。281271.0 在冻结输入上复现，原生 K、V 与矩阵积先舍入至 BF16 再加偏置的结果相同。

281275.0 分离了 BLAS 选择与 split-K。保留 FP32 归约，显式 cuBLAS 禁用 split-K 后三个投影均匹配候选，cuBLASLt 允许 split-K 时则匹配原生。281282.0 仅在原生带偏置线性层前向禁用 split-K，包含 24 层输出在内的 41 处记录全部匹配 281262.0 候选。此对照未检验反向。

SHA-256 (281262.0 / 281262.0 / 281271.0 / 281275.0 / 281282.0) `c68fafba9a4e6d53404dcc570b1f7ae4ba0b08da6224e8d85a4509343af7cd0c` / `e158c07c52d21bde613f8a2ae2f59a6a51fcf82a07b37af61f6d856e9d8c0844` / `2eb25af73c69d4db44e7e743bfa24fc1e95032080027b31a7e80747de2417950` / `5057d70cf86c2e406d7e760ef98fea5ddcad8a4082487a0ff428bf74e9768539` / `d11bac4fac2d857408f9c462e42a68186cfdcad4c2856fc81ec4200395b0f606`
