# Qwen2.5-Omni 独立候选加载检查

仅用于固定快照 966424e7、Transformers 4.56.2 和 Jittor 兼容层的独立进程。先在无卡环境使用 NumPy 1.x、MKL 2024.2 和经 SHA-256 校验的 SLEEF xpowf 库。设置 MKLDIR 和动态库路径，在本目录运行 `python prepare_buffers.py <config.json>`。值仅来自配置与数值库。参考归档只供检查，不能参与生成。

候选进程在模型构造前设置 SIDE=candidate，调用 `meta_fix.install()` 和 `init_buffers.install()`。前者使无设备请求的 FP32 类型转换保留 meta 状态。后者处理 54 个旋转频率、218 个 BF16 sinc 与 FP32 Kaiser 窗滤波器、一个音频位置编码。视觉频率沿用原构造器，DiT 的持久缓冲区由第五片权重提供。无卡检查不能替代 CUDA 对拍。

## English

Use an isolated candidate process with revision 966424e7, Transformers 4.56.2 and Jittor compatibility. Before allocating a GPU, configure NumPy 1.x, MKL 2024.2, MKLDIR, the library search path and the SHA-256 checked SLEEF xpowf library. Run `python prepare_buffers.py <config.json>` here. Only configuration and numerical libraries supply values. Reference data is reserved for verification.

Set SIDE=candidate and call `meta_fix.install()` and `init_buffers.install()` before construction. A dtype-only FP32 conversion preserves meta placement. Constructors handle 54 rotary frequencies, 218 filters with BF16 sinc and FP32 Kaiser windows, and one audio position table. The vision frequency uses its original constructor and the persistent DiT buffer comes from shard five. These checks do not establish CUDA parity.

`placement.bind(model.thinker, model.thinker.model.embed_tokens.weight.device)` 将两处位置计算方法内未指定设备的 arange 放到词嵌入所在设备。仅当前实例的函数使用局部工厂，保留原方法字节码。771 个输入位置的三轴索引与独立构造的 27×27 网格相符，位置偏移为 -702。

This call places implicit ranges on the embedding device in the two position helpers of the current thinker. It preserves the original function bytecode and limits the factory to the bound instance. All three axes for 771 input positions matched a separately constructed 27×27 grid with delta -702.
