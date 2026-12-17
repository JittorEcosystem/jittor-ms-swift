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
