# ModernBERT Jittor 原例 L1/L3 验收

`tests/train/test_cls.py::test_bert` 在 Step 269473.0 使用 qh04 的 1 张 RTX 4090 完成。原 Pytest 通过，零跳过。复用 Native 263929.0 的原例证据。

Jittor 以 SDPA、FP32 参数和 FP16 AMP 执行 990 个微步、248 次 Trainer 更新。实际 Adam 更新 244.0 次，AMP 跳过 4.0 次。5 份 checkpoint 均完整读回，最后的 checkpoint 在 CUDA 上执行了原例的 20 条推理。框架 fallback 为 0。

运行时为固定 CUDA 源码 9896a644 加托管 FlashAttention 配置补丁。该作业设置 `JITTOR_TORCH_DISABLE_FLASH_ATTN=1`，同时省略 Jittor 提供的 FlashAttention 包与发行元数据，ModernBERT 随原配置选择 SDPA。默认部署行为由部署测试核验。

原例 L1/L3 已验收。L2 和适用 L4 仍待单独验收。参见[证据](a-modernbert-original-269473-20261216.json)和[配置补丁](a-modernbert-original-269473-20261216.patch)。

## 批次顺序与分类头初值

279386.0 导入 flash_attn.layers 失败。279426.0 沿用原 SDPA 环境，隔离可选 FlashAttention 包，在 cscg-qh04 单张 RTX 4090 上运行 463 秒，核心 168bd96c0，Transformers 4.56.2。后端回退和参数更新均为零。

训练集与验证集的有序数据哈希均与两份归档一致。原生 263929.0 记录的第 1、2、3、4、38 批输入 ID 哈希全部匹配，其中第 38 批形状为 [2, 3141]。第 668 批无原生记录。138 个初始参数中仅 classifier.weight 哈希不同。保留 269473.0 的原有结论，训练 L2 仍待验收。回执 SHA-256 为 `9b3b35b1ba3d274dc44280af4145a228d12bab60c766ea30ac4d133737f62433`。

## 截断正态初始化

279514.0 用 2 × 768 的 FP32 张量复现了绝对边界被再次缩放后裁剪的问题。仅剩 92 个不同取值，标准差为 0.002552，原生为 0.031927。[兼容层修复](https://github.com/King-Wood-Shen/jittor/commit/deefcebed7f7402b80b7e550e7ed31605ca8722b)在目标设备上通过逆分布函数采样。修复后最小样本标准差为 0.031901，1536 个取值互异，与原生逐项比较仍全部不同。

279641.0 通过 5 项 CUDA 测试，覆盖随机状态回放、数据类型、梯度、别名和边界。ModernBERT 分类头有 1536 个不同取值，标准差为 0.031870，最大绝对值为 0.072044，后端回退为零。分类头哈希仍与原生归档不同。两个步骤均使用 cscg-qh04 单张 RTX 4090，分别用时 459 和 608 秒。未进行训练更新，未新增 L2。

- Native SHA-256 `80a8ee764f2e4478bac079865b0c94b51e0f191e663b43f7e6b47f975fc5fc2a`
- Jittor SHA-256 `adbc417cb4237f345acdb19b0d3ff2a72819313bc09cb484f4974c1ebc73cde6`
