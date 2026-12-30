# InternVL2.5-1B-MPO 图像用例 CUDA 验收

`tests/test_align/test_template/test_vision.py::test_internvl2_5_mpo`

两端均通过原始英文与中文全文断言，362 条记录的形状、类型、设备和数值哈希逐项一致。该修复配置通过 L2，保留历史 L1 证据，固定版计数不变。

| 运行端 | Step | 节点 | 耗时 | 采样显存峰值 |
|---|---|---|---|---|
| PyTorch | 274612.0 | cscg-qh06 | 00:00:27 | 3178 MiB |
| Jittor | 279267.0 | cscg-qh04 | 00:12:32 | 3156 MiB |

每步使用一张 RTX 4090，步内两次可见性检查均返回同一 UUID。两端 637 个 BF16 参数张量均与原检查点逐值相同。Jittor 累计回退计数结束时为零，由单调性推得起始值为零。保留原比较器的绝对与相对容差 0.01。25 个缓冲区、269 条输入、1 个视觉输出和 67 步各 151674 维 logits 的最大绝对差均为零。

原像素张量显示 bfloat16，Torch 视图显示 torch.bfloat16，已核验实际类型、数值与设备相同。仅在记录轨迹时使用视图，前向仍接收原张量。运行入口恢复旧模型类型别名和脚本导入，官方测试文件未改。

279013.0 有 37 步解码超差。279117.0 精确复现两端各自结果。279173.0 的首层查询、键和值一致。单查询全上下文推理沿用原生分派后，投影前 78 项、投影后 174 项差异全部消失。独立环境在 8f5eb88d2 上仅替换适配器。279219.0 编译超时，最终作业复用编译缓存。未评估性能与训练。

`CUDA BF16, Transformers 4.46.3, CUDA 13, JITTOR_FLASH_ATTN_EXTERNAL_WHEEL_MATH=1, JITTOR_MPO_DENSE_DECODE=1`

[ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) · [95525caa7](https://github.com/King-Wood-Shen/jittor/commit/95525caa70e9b1fc7a0896b005cfee228c0a97d5) · [JSON](f-astra3-internvl25-mpo-image-profile-20261219.json) · [L1](b-internvl25-mpo-original-l1-20261210.md)
