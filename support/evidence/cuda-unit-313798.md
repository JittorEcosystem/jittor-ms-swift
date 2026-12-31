# Qwen2.5-VL-3B-Instruct · CUDA L1 · 313798.0

[tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py#L80)

2026-12-28，cscg-qh04 单张 RTX 4090，Slurm 退出 0:0。JUnit 用时 694.152 秒，1 项通过，无失败、错误或跳过。原始图片全文断言通过。与原生 306934.0 比对，26 个提示 token、64 个输出 token 和 318 字符全文均一致。工作进程的 3,754,622,976 个参数都是 cuda:0 上的 Jittor Var，父进程和工作进程回退均为 0。

[图片独立配置](https://github.com/JittorEcosystem/jittor-ms-swift/commit/38aac103463dd9b327603dbcf2a8cb8e4fd434a8)使用 vLLM 0.29.0，限制为单序列，跳过多模态预分析。保留原模型、图片、8192 上下文、0.6 显存比例与原断言。313078.0 定位到视觉首块 QKV 投影差异，313139.0 对照融合偏置及取整顺序。313267.0 在第 46 个输出 token 分叉。313520.0 对 32 个视觉块应用同一融合 QKV 投影，37 处视觉摘要与原生一致。关闭 Jittor 自动图重放后，313646.0 的 46 次前向都计分，第 46 个 token 的两个候选同分。

本项只登记该配置的 CUDA L1 功能结果。313646.0 虽然视觉投影相同，语言第 0 层输出摘要仍有差异。未验收逐层数值或性能。

Qwen/Qwen2.5-VL-3B-Instruct

SHA-256

- test_vllm_vlm.py d4ec570b932924562b780308b126e366fad5340c9887d9cdfb49f0b85f72913f
- cat.png c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da
- model-00001-of-00002.safetensors 41a8895c164b4d32bae6b302f4603fcbc1797f32dafa45c7e9bcda23c6755df8
- model-00002-of-00002.safetensors 365531ff8752420e89dee707b79d021fb2d6e25abafe486f080555a4fe6972e4
- raw.log 9b6e6a23359d9f6950c7e50dd971bd6799b154dedc31fa1eaa02b94e720cc5c6
- runner.log 169dadd421106bc7c2ea11e4ad89af0e3ecba79d008f27ec4bde3f8e4c349400
- junit.xml 0ba67c62bab39a816e10cf5d4af10516340a9381b8fe81bf7a5824812805f911
- generation-trace.jsonl 679dc384e175c5f137703092d5f19a984573f354e95ef65dff8c2a1fc63fb4c3
- worker-evidence.json 83d0b5c7a54c1eb72e1bf691456b8084ad2eff031a6cc96076f445b183d258c4
- receipt.json df5f36afd865f97760caaf0587dd7582ffa4a062abf1e0f6360bffb542fbf3c0
- step 7ebb21992c1bace6867ab8105750758d70e82af4314af0ce11a033e0634baced
- device 300c14a2a7c2170c63948b722fb14f1473b52618a61d3bd9c47f9d64120d0d0a

## 独立预填充配置

原生 307233.0 和 Jittor 316639.0 分别在 qh08 使用一张 RTX 4090。两端提示 ID 相同。独立配置在预填充时使用已核验的归一化、融合偏置 QKV、旋转位置编码及因果注意力路径。从第 5 层起，注意力后的归一化也使用已验证的归约顺序。

[36 层两路返回的 72 个摘要](qwen25-image-prefill-316639.json)全部一致。每个张量为 754 × 2048 个 BF16 值，按连续 FP32 表示计算摘要。两端首词元均为 785。该对照未覆盖最终归一化、完整分数及后续解码，不改变官方用例的验收等级。

## 首次解码对照

[316714.0 的逐步结果](qwen25-image-decode-316714.json)来自 qh15 单张 RTX 4090，复用了原生 307233.0。两端的 26 个展开前的提示 ID 和前 15 个自然生成词元均相同。预填充的 74 处摘要全部一致，包含最终归一化的输出和全部 151,936 个分数。

首次解码前恢复候选原有解码路径。第 0 层两路返回各有 2,048 项，分别有 1,731 和 1,373 项不同。该步有 140,980 个分数不同，最大绝对差 0.25。后续 14 次解码的 1,036 处摘要均不匹配。仅记录分叉，不增加数值验收。

## 图片首次解码第 0 层

[逐算子对照](qwen25-image-split-317529.json)复用原生 317133.0。早期采集 317136.0 未复现历史输出，未用于判定。317429.0 按实际块表读取 48 块中的 755 个位置，K 和 V 的摘要均与原生一致，注意力上下文仍有 195/2,048 项不同。317492.0 用保存的输入对比 1 至 6 分块，仅 6 分块全等。

317529.0 保留缓存写入和调度，只在首层首次解码使用 6 分块结果。15 个测点均逐位一致，Jittor 回退次数为零。尚未核验该配置的其余 35 层及分数，验收等级不变。

## CUDA v2 图片原例

[原生 306934.0 与候选 313798.0](qwen25-image-313798.json) 各在 qh04 使用一张 RTX 4090，分别运行 vLLM 0.7.3 和 0.29.0。原生入口校验原图，双端的 12 个模型文件、提示词元、输出词元及 318 字符描述均一致。两份独立 JUnit 均通过固定版全文断言。按上述配置计一次，复用已有 L1。原生 306511.0 失败及后续独立探针差异保留。不引用视频实载记录，不计模型 L2、训练或性能。
