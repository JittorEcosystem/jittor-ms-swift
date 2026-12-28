# 单测 2 的隔离 CUDA 复现

这些文件用于单独的验收进程，未注册到发行包。保留原生参考、官方模型、原断言及阈值。以下改动分别用于不同用例。

- InternVL2.5-4B 使用 LMDeploy 0.7.1。先核对 `lmdeploy/turbomind/deploy/module.py` 的 SHA-256 为 `a290331864bad6b7257be849e95eae5b32e739a2177f62f40d531e6d076f0490`，对候选独立副本应用 `lmdeploy-071-qkv.patch`。验证偏置输出为 [2560]、矩阵输出仍为 [2, 2560]。见 [307325.0](../../support/evidence/lmdeploy-internvl2_5-pipeline-307325.md)。
- 两个 Guard 使用 Transformers 4.56.2。在独立候选进程构造模型前调用 `rope_sleef.install()`。只适用默认 RoPE、head_dim 128、基数 1,000,000 的 Qwen3。用下方命令从 SLEEF 3.8 源码构建，将 standalone.so 放在脚本旁。见 [307370.0](../../support/evidence/qwen3guard-complete-l2-307370.md) 和 [307423.0](../../support/evidence/yufeng-complete-l2-307423.md)。
- Llama3 使用 Transformers 4.48.3。只在独立候选进程调用 `rope5.install()`，保留原频率缩放公式，在相加前分别求值两项，避免融合改变 FP32 舍入。
- `target_build.py` 供离线续编使用。仅适用于已有 Linux-6.1.188-xcc、arch4dd62c4bba 构建记录的独立缓存。使用原解释器、编译器与 CUDA 架构，保留 JITTOR_HOME、JITTOR_TORCH_EXTENSIONS_DIR 和 JITTOR_FLASH_ATTN_JITTOR_SRC，令 CUDA_VISIBLE_DEVICES 为空。脚本从实际 flash_api 编译命令读取目录，定位同 ABI 的核心库，调用 Jittor 原构建器校验和构建。不能跨不兼容目标复用。

从 SLEEF 3.8 源码根目录执行以下命令。归档 SHA-256 为 `a12ccd50f57083c530e1c76f10d52865defbd19fc9e2c85b483493065709874a`。

```bash
gcc -O2 -fPIC -shared -ffp-contract=off -DENABLE_PUREC_SCALAR -Isrc/common -Isrc/arch -Isrc/libm src/libm/sleefsimdsp.c src/libm/rempitab.c -lm -o standalone.so
```

### MiniCPM4-0.5B 诊断

在独立主机进程中，用模型配置、上述 SLEEF 动态库路径及 MKL 2024.2.0 的 libmkl_rt.so.2 路径调用 `minicpm4_cache.build`。仅覆盖 32768 个短上下文位置。309702.0 中两端 290 个状态条目一致。使用 `pairing.Pairing` 逐请求核验前缀，第二轮在第 41 个位置分叉。可比位置中仍有 7,089,274 个分数超差，未通过 CUDA L2。

### 视觉模型的文本旋转频率

在独立候选进程中，使用同一份 standalone.so。MiniCPM-V 4.5 和 MiniCPM-o 2.6 对应 Transformers 4.51.3，分别调用 `minicpm_vision_rope.install('minicpmv')` 和 `minicpm_vision_rope.install('minicpmo')`。Ministral 2512 使用原有分开求值的 YaRN 配置与 Transformers 5.7.0，调用 `yarn_sleef.install()`。这两个入口只用于基数 1,000,000、宽度 128 的模型。验收需另核对所有加载条目及历史请求位置上的 BF16 正余弦。

### XComposer2.5 的独立修复配置

原始 test_xcomposer2_5 将 torch.float16 作为第二个位置参数传入。xcomposer25.patch 让 torch_dtype 同时接受位置参数和关键字，并在两个设备钩子注册后返回模型。仅对独立的 ff512877 副本使用 git apply -p4。运行 python3 tools/unit_cuda_mac2/check_xcomposer25.py 可在临时副本核对接口和钩子位置。此检查不计为 CUDA 或默认安装验收。

### Qwen-VL-Chat 的 TurboMind 权重维度

在含 Qwen-VL-Chat 子目录的工作区使用原生 Torch 运行 qwen_vl_dimensions.py。它只读取元数据，逐层检查 32 组 w1、w2 和 c_proj 的形状。确定 96 个投影均使用 11008 后，在两个独立的 LMDeploy 0.7.1 副本中分别运行 python qwen_vl_width.py <副本中包含 lmdeploy 的目录>。转换器原先将门控分支总宽度 22016 用于每个分支，多分配 8657043456 字节。此修复只处理指定形状的 QWenLMHeadModel 视觉配置，不改变模型参数、精度和原测试。元数据验证不代表 CUDA 验收。

在独立候选工作目录运行 qwen_vl_meta.py。它只在 LMDeploy 0.7.1 的 Qwen 视觉模型创建空参数时启用 Transformers 的 no_init_weights，避免对 meta 参数做随机写入。仍需从原检查点载入实际权重。部署前核对所有 853 个参数名和形状。无卡检查时 579 个参数使用 meta，另 274 个参数位于主机，均有对应的检查点数据。

qwen_vl_format.py 按 Qwen-VL 分词器 from_list_format 的编号和空格处理开头的裸图像占位行，保留已带编号或嵌入正文的占位符。参数为独立环境中包含 lmdeploy 的目录。311489.0 的原始两路输入在第 14 个零基位置出现 5 个 token 的前缀差异。修复后原生 311553.0 在 qh10 单卡通过原断言，独立参考仍需与候选端比较。

### Yi-VL-6B 单卡配置

`yi_vl/` 保留 312319.0 使用的频率计算和扩展加载代码。仅用于独立配置，不能认定为默认 CUDA 支持。Swift 加载器使用 dc3048a，Yi 使用 f73194c，Transformers 为 4.48.3。两端均保留原始 test_yi_vl。原生 312050.0 与候选 312319.0 的状态、139 个生成词元与回复一致，分数不一致。

脚本使用工作器目录结构。频率计算依赖单独编译的 SLEEF FP32 xpowf，不读取参考参数。命令行自检才读取原生哈希。扩展使用 sm_89 的 BF16 96 和 128 模板。指定模块前需按 faenv.sh 离线构建并记录主库与 packed 库的 SHA-256。direct.sh 选用预编译模块，校验当前进程只映射一套 Jittor 核心，核对生成头文件和两份动态库。仓库不包含二进制文件、模型或私有运行目录。compare.py 接收两个完整的步骤目录，逐步比较输入、回复、词元、状态与分数，当前记录预期在分数比较处失败。

### CodeGeeX4 分叉复核

`codegeex4/compare_prefix.py` 接收原生、候选两个步骤目录。需要 JUnit、exit、receipt.json、state.json 和四轮 logits 数组。只对输入和历史相同的步骤统计差值，包含第一次产生不同词元的那一步。完整比较仍检查全部状态、输入、生成词元、文本和分数。312408.0 和 312409.0 的第二轮在第 8 步分叉，复核程序按预期返回失败。

`offline.py` 和 `glm_dtype_fixture.py` 是这两个步骤的独立加载配置，依赖本地快照、预编译扩展和私有工作器目录。仅在独立测试进程内使用。`buffer_check.py` 是后续无卡复现，读取同一快照第一片及两个步骤的状态。按 BF16 注册载入的频率只对齐缓冲区类型，未改变 256 个位置的缓存。CUDA 作业未采用此后续修改。

### Valley 加载与分数复核

仅在候选独立进程内将 `valley/` 加入模块路径，设置 `SIDE=candidate`，在创建模型前调用 `repair.install()`。本次限定 Transformers 4.55.2、Valley-Eagle-7B 4817fd0、BF16。旋转频率由配置独立生成，依赖相邻私有目录 `mac2-guard26/standalone.so` 提供的 xpowf，使用前核对 SHA-256。视觉注意力头按请求精度转换，原生端保持原样。

`python valley/compare_prefix.py <原生步骤目录> <候选步骤目录>` 读取两个步骤的 JUnit、退出码、状态、receipt.json 和两轮 logits 数组。仅相同前缀可比较分数。完整比较要求两轮输入、分数哈希、生成词元、回复和模型状态相同。
