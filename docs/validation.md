# 验证记录

[中文](validation.md) · [English](validation.en.md)

单测优先；其余按常用核心任务、扩展、规模化及专项场景排序。

CUDA 验收 v2 对既有证据另作判定；旧测试结果和失败保留在原记录中。验收按固定上游原例及用户明确要求的配置，额外扩展不阻塞原例结项。仅改变规则不提升任务状态。见[测试规则](testing.md#cuda-acceptance-v2)。

[支持范围](support.md) · [测试说明](testing.md)

<a id="unit-tests"></a>

## 单测

<a id="fully-accepted-unit-tests"></a>

### 官方单测总进度

| 已收集总数 | 完整验收合计 | CUDA 完整验收 | CPU / 主机完整验收 | CUDA L1 通过 | CUDA L2 通过 | CUDA L3 通过 | CUDA L4 通过 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 634 | 401 | 291 | 110 | 290 | 146 | 11 | 33 |

总数按固定上游版本已收集的 pytest 用例 ID 计。完整验收要求用例的所有适用等级通过。CUDA 各等级按已发布批次中复核的证据计，同一用例可出现在多个等级。

[去重后的已验收用例 ID](../support/accepted-unit-nodes.json)

[此前固定 softmax 归约顺序的配置](../support/evidence/mpo-video-l2-319947.md) · 仅限 306550.0 原生阶段和 319947.0。

[InternVL2.5 MPO 图片](../support/evidence/mpo-image-326461.json) · PyTorch 323929.0 与 Jittor 326461.0 各用一张 RTX 4090，英文和中文回复均通过原始全文断言。两端采用 Transformers 4.46.3，仅在本模型的 Swift 加载进程中把旧类型名 internvl2_5 映射到 internvl_chat，固定版测试和模板保持不变。637 个参数张量均与检查点一致，362 个数组全部有限且一致，含 67 步分数。Jittor 零回退。本例只做推理，无性能声明。279267.0 的历史配置另列。

[InternVL2.5 MPO 视频](../support/evidence/mpo-video-324100.json) · 在 Transformers 4.56.2 下，PyTorch 324080.0 和 Jittor 324100.0 各用一张 RTX 4090，均通过完整回答断言。两端都将旧模型名解析为 internvl_chat，保留原模板。此前固定 softmax 归约顺序的分数结果仍仅适用于原限定配置。

[12 月 13 日复测进度](validation-status-20261213.md)

### LMDeploy · CUDA v2

[Qwen2-VL](../support/evidence/g-astra2-qwen2-vl-20261218.md) · [Qwen2.5-VL](../support/evidence/g-astra2-qwen2-5-vl-20261218.md)

两项均按记录的限定配置完成验收，原断言和独立原生对照均通过。两项均无训练或状态恢复要求。单独测速未通过，原例未要求性能，不宣称加速。

<a id="streaming-split-319156"></a>

### Qwen2-7B-Instruct · tests/train/test_sft.py::test_llm_streaming

[三个 CUDA 步骤与时序](../support/evidence/streaming-split-319156.json)均在 qh04 各用一张 RTX 4090。原生 313664.0 通过。候选 319065.0 按 128 行分块计算 FP32 交叉熵，在单次反向后释放保存的张量，完成 64 个微批次和 16 次更新。随后在 CPU 合并 LoRA 时因缺少 oneDNN 导致 pytest 失败。使用 oneDNN 3.9.1 离线合并保存的适配器后，319156.0 仅续跑最后的推理调用，用时 236 秒，峰值 15,150 MiB，回退计数为零。两端问候回复均非空，内容不同。候选未计整项通过。

所有微批次的输入编号、标签和掩码一致。微批次损失与最终适配器参数的最大绝对差分别约为 0.001795 和 0.001263。梯度范数从首次记录的更新起就有差异，未验证完整梯度及优化器状态。四片权重加载约 88 秒。推理主循环用时 134.06 秒，其中 39 段互不重叠的缓存文件生成区间合计 131.54 秒。文件时间戳不能单独测定编译耗时或证明稳态性能。

首次优化器更新前，第一个微批次的原生损失为 0.33050391，候选为 0.33013940。汇总最终 196 组 LoRA 参数，两端增量之差的 Frobenius 范数为原生 LoRA 增量范数的 32.61%。对称分解中，B 因子差异项的平方范数占总差异平方范数的 99.86%。证据列出交叉项，并用 QR 分解逐组复核。现有记录无法确定最先出现差异的层。

### Qwen2.5-0.5B-Instruct · tests/train/test_channel.py::test_channel

[CUDA 替代配置](../support/evidence/channel-327043.md) · 两端均用双通道合成数据完成 93 次更新。7B 原例仍待验收。

### Qwen2-0.5B-Instruct · tests/train/test_packing.py::test_llm

[CUDA 替代配置](../support/evidence/packing-327240.md) · 两端均完成 21 次更新、LoRA 合并及 11 条推理。7B 原例仍待验收。

<a id="grpo-zero2-native-328131"></a>

### Qwen2.5-0.5B-Instruct · tests/train/test_grpo.py::test_llm_zero2

[原生替代 328131.0](../support/evidence/grpo-zero2-native-328131.json) 使用两张 RTX 4090 和 DeepSpeed 0.19.7。原 1.5B 配置两次均在完成两步后于进程 1 反向传播时显存不足。0.5B 在 100 条 NuminaMath-TIR 样本上完成 50 步，两进程均通过 pytest。11 条日志中 9 条梯度范数非零，两个优化器分片均通过完整性校验。两进程重载检查点后均正确回答 1 + 1。原配置和 Jittor 对齐仍待验证。

<a id="grpo-vzero-native-328167"></a>

### Qwen2.5-0.5B-Instruct · tests/train/test_grpo.py::test_llm_vllm_zero2

[原生替代 328167.0](../support/evidence/grpo-vzero-native-328167.json) 使用两张 RTX 4090 和 DeepSpeed 0.18.2。vLLM 0.21.0 同进程运行，使用即时执行、一级休眠及模型和优化器卸载。原 1.5B 配置在首次 AdamW 更新时显存不足。0.5B 在 100 条 NuminaMath-TIR 样本上完成 50 步，两进程均通过 pytest。11 条日志中 10 条梯度范数非零，两个优化器分片均通过完整性校验。两进程重载检查点后均正确回答 1 + 1。原配置和 Jittor 对齐仍待验证。

<a id="grpo-vl-native-328120"></a>

### Qwen2-VL-2B-Instruct · tests/train/test_grpo.py::test_mllm_pt

[原生 328120.0](../support/evidence/grpo-vl-native-328120.json) 在两张 RTX 4090 上通过 pytest。加载检查点时保留推理列过滤，缓存解码采用模型生成的位置索引，长度从 517 变为 1。完成 100 步，末检查点推理返回图像描述。21 次日志的奖励和梯度范数均为零，第 50 和第 100 步模型文件相同，优化器文件不同。尚未证实有效学习或与 Jittor 对齐。

<a id="grpo-minimal-327685"></a>

### Qwen2-0.5B · tests/train/test_grpo.py::test_grpo_minimal

[两步对比](../support/evidence/grpo-minimal-327685.json) · 原生 246821.0 和候选 327685.0 各使用两张 RTX 4090，在不同兼容修复下通过 pytest。候选两个进程的后端回退均为零。保存的 336 个适配器张量逐项一致。两端两步的奖励、损失和梯度范数均为零，最终 672 个 AdamW 矩张量也全零。生成长度和同一推理请求的回答有差异，数值对齐及非零更新仍未验证。

<a id="freeze-full-vit-328119"></a>

### Qwen2-VL-7B-Instruct · tests/train/test_freeze.py::test_full_vit · 328119.0

[五步对比](../support/evidence/freeze-full-vit-328119.json) · 两端各使用两张 RTX 4090，选中相同的 385 个视觉张量。候选 328119.0 采用串行加载和分组 L2 归约，pytest 通过，后端回退为零，保存了四个模型分片、优化器和调度器。原生 324945.0 与候选首步梯度范数分别为 136 和 62.14，验证词元准确率均为 0.5385，验证损失分别为 1.459 和 NaN。数值验收未通过。

[跨卡复制复测](../support/evidence/freeze-full-vit-328654.json) · 复制前等待目标卡计算流后，328605.0 通过 8 项复制回归，两批初始验证损失均为有限值。328654.0 在两张 RTX 4090 上通过 pytest，保存四个模型分片、优化器和调度器状态，后端回退为零。候选与原生 324945.0 的验证损失分别为 1.476 和 1.459，首步梯度范数分别为 61.51 和 136，验证词元准确率分别为 0.5769 和 0.5385。数值验收仍未通过。

[BF16 层归一化训练](../support/evidence/freeze-full-vit-330131.json) · 330131.0 在两张 RTX 4090 上通过 pytest，完成五步并保存四个模型分片、优化器和调度器状态。候选串行加载数据，宽度 1280 的训练路径执行 1,235 次，回退为零。候选与原生 324945.0 的首步梯度范数分别为 60.98 和 136，验证损失分别为 1.479 和 1.459，验证词元准确率分别为 0.5769 和 0.5385。数值验收仍未通过。

[双端串行加载对照](../support/evidence/freeze-full-vit-330509.json) · 原生 330509.0 和候选 330131.0 均在 qh09 使用两张 RTX 4090，通过五步测试。21 次图片读取的文件哈希顺序一致，385 个可训练张量的名称和大小相同。两端验证词元准确率均为 0.5769。原生与候选验证损失分别为 1.469 和 1.479，首步梯度范数仍有差异，分别为 137 和 60.98。文件核对尚不能证明预处理后的输入张量一致。数值验收仍未通过。

<a id="freeze-lora-vit-327884"></a>

### Qwen2-VL-7B-Instruct · tests/train/test_freeze.py::test_lora_vit · 327884.0

[候选 327884.0](../support/evidence/freeze-lora-vit-327884.json) 使用两张 RTX 4090，数据加载器以单工作线程延迟预取，通过 pytest，后端回退为零。5 步中每步均观测到全部 256 个视觉 LoRA 张量更新，梯度及 AdamW 两组矩均为有限值，已保存适配器。第 1 和第 5 步日志的损失为 7.416 和 7.73，[原生 324801.0](#execution-compat6-freeze-lora-vit-native-20270101) 单卡对应值为 2.416 和 1.016。原生回执仅保留父进程预览。离线复核另见工作进程训练读图 19 次，验证读图 1 次。按重建顺序，首次更新涉及的图片数为原生 7 张、候选 3 张。采用修正后的采样器离线对照，19 个训练微批顺序、含验证集的 40 条词元和标签、20 张图的网格及像素摘要全部吻合。原生 GPU 作业未保留逐批记录，损失差异及恢复能力仍待核查。

[验证损失复核](../support/evidence/freeze-vit-eval-327884.json) · 原生 324801.0 为 1.461。候选 327606.0 和 327884.0 虽然 pytest 退出成功，验证损失均为 NaN。离线核对两端的标签裁剪逻辑，两条分支均保留 12 和 14 个目标。现有日志无法定位首个非有限值，该用例仍未验收。

<a id="freeze-lora-vit-327606"></a>

### Qwen2-VL-7B-Instruct · tests/train/test_freeze.py::test_lora_vit

[候选 327606.0](../support/evidence/freeze-lora-vit-327606.json) 在两张 RTX 4090 上通过跨卡标量和交叉熵检查后通过 pytest，后端回退为零。完成 5 步更新并保存适配器，仅视觉块内的 256 个 LoRA 张量可训练。候选数据加载进程数从 1 改为 0，[原生 324801.0](#execution-compat6-freeze-lora-vit-native-20270101) 使用单卡。原配置运行及梯度、优化器对比仍待验证。

<a id="sequence-resume-328964"></a>

### Qwen2-0.5B · tests/train/test_resume_from_checkpoint.py::test_resume_from_checkpoint

[CUDA 证据](../support/evidence/sequence-resume-328964.json) · 原生 327932.0 和候选 328964.0 均在两张 RTX 4090 上通过序列并行与样本打包测试。两个进程各自完成 10 步训练，再在原进程中从第 5 步恢复。第 6 步的连续训练与恢复训练损失绝对差分别为 0 和 1.1921e-7，均低于 0.01。候选零回退。仅确认 L1。跨框架最大损失差约 0.045733，梯度范数和 token 准确率也有差异。独立进程恢复及优化器状态对齐仍待验证。

<a id="kto-llm-327545"></a>

### Qwen2-7B-Instruct · tests/train/test_kto.py::test_llm

[CUDA 证据](../support/evidence/kto-llm-327545.json) · 原生 251356.0 与候选 327545.0 各在一张 RTX 4090 上通过 pytest。候选为唯一的验证样本选取一条不同的训练回答做 KL 对照，完成 13 次更新，在第 5、10、13 步保存，合并 LoRA 后生成一条非空回答，后端回退为零。合并前后 30 件检查点文件摘要一致。L1 仅限此次调整后的运行。原生 KL 配对、梯度与优化器状态尚未核对，L2 和 L3 待验。

<a id="dpo-mllm-327937"></a>

### Qwen2-VL-7B-Instruct · tests/train/test_rlhf.py::test_mllm

[训练与续跑对照](../support/evidence/dpo-mllm-327937.json) 每次使用一张 RTX 4090。原生 311073.0 重载时显存不足，311312.0 单独完成推理。候选 327662.0 使用融合反向，输出投影裁去未监督前缀。327846.0 停在第 12 步后，327937.0 从第 10 步恢复 392 项优化器状态，按 4、4、2 个微批累计，保存第 13 步检查点并合并 LoRA。重载时显存不足，回退为零。第 5、10、13 步验证损失均超差，末次候选为 0.59109，原生为 0.64674。另起进程的 328070.0 加载并合并已保存的适配器，输入 373 个词元，生成 27 个，回退为零。原生推理仅留计数可供对照。原例仍待验收。

[BF16 LayerNorm 诊断](../support/evidence/dpo-mllm-328441.json) · 单张 RTX 4090 上，同一残差输入在两种梯度模式下产生两种输出。阻止跨层归一化融合后输出一致，与先同步输入的结果相同。首个微批缩放后损失从 0.17401570（328270.0）变为 0.17328697（328441.0）。策略与参考在 24 个观测位置中有 23 个一致，语言模型末层归一化仍有差异。7 项 CUDA LayerNorm 回归通过，DPO 整体验收仍待完成。

[同进程复测](../support/evidence/dpo-mllm-328497.json) · 修复 BF16 LayerNorm 后，328497.0 在单张 RTX 4090 上完成 13 步，后端回退为零。第 5、10、13 步验证损失分别为 0.615166、0.618951、0.613979，原生 311073.0 分别为 0.644718、0.658619、0.646739，三次均超差。执行垃圾回收后，重载合并权重时仍因显存只剩 23 MiB 而无法复制 130 MiB 数据，未进入生成阶段。

<a id="kto-mllm-328009"></a>

### Qwen2-VL-7B-Instruct · tests/train/test_kto.py::test_mllm

[CUDA 证据](../support/evidence/kto-mllm-328009.json) · 原生 250949.0 与候选 328009.0 各在一张 RTX 4090 上通过 pytest。原生作业记录的测试文件及 KTO、RLHF、SFT 三个训练入口的 SHA-256 均与候选一致。两端都从训练集选取不同回答，为唯一的验证样本构造 KL 对照。候选按固定顺序对词表求和，每次最多重算 128 个序列位置的梯度。候选完成 13 次更新，在第 5、10、13 步保存，合并 LoRA 后生成一条非空回答，后端回退为零。合并前后 30 件检查点文件摘要一致。L1 仅限此次调整后的运行。原生 KL 配对、梯度与优化器状态尚未核对，L2 和 L3 待验。

<a id="hf-dpo-327297"></a>

### Qwen2.5-3B-Instruct · tests/megatron/test_rlhf.py::test_hf

[CUDA 证据](../support/evidence/hf-dpo-327297.json) · [原生 321082.0](#execution-astra2-hf-dpo-native-321082) 与候选 327297.0 各在一张 RTX 4090 上通过官方 HF DPO 测试，均完成 100 次更新。候选后端回退为零。全部 1598 个微批的输入、标签、位置和步号一致。损失与最终 LoRA 权重的最大绝对差分别为 0.0060131 和 0.0024693。仅确认 L1，原生补采 327742.0 与候选的 504 个 LoRA 张量初值完全一致。前两步梯度零值位置分别有 493 和 623 处差异，AdamW 状态也有差异。原生补采与 321082.0 的前 16 个微批损失完全一致，首次更新后出现偏差，原因待查。

<a id="pt-split-303481"></a>

### Qwen2-7B-Instruct · tests/train/test_pt.py::test_llm

[候选运行记录](../support/evidence/pt-candidate-327385.json)。327385.0 在单张 RTX 4090 上通过同一次原始 pytest，后端回退计数为零。50 个微批的输入和累积归约分母均与原生一致，完成 13 次更新，在第 5、10、13 步评估并保存，合并权重写出四个分片后完成推理。DataLoader 提示使用单线程预取。原有主机合并阶段采用通用 CPU 算子。微批损失最大绝对差约 0.000852。第 1、7、50 微批的梯度相对 L2 误差分别为 27.52%、24.73%、24.77%，三次梯度的零值位置均有差异。数值对齐和完整验收仍未通过，不作性能声明。

[原生 PyTorch 记录](../support/evidence/pt-native-327304.json)。单张 RTX 4090 上，294612.0 在反向传播时显存不足。327275.0 启用可扩展显存段，仅在第 7 个微批将 27 份检查点输入暂存到主机，完成训练后在加载合并模型时显存不足。327304.0 另在推理前回收不可达的训练对象，已分配显存从 14.43 GiB 降到 18.25 MiB。原生 pytest 通过，完成 50 个微批、13 次更新、三次评估、LoRA 合并和推理。该记录仅覆盖原生端。

[分阶段 CUDA 记录](../support/evidence/pt-split-303481.json)。两个步骤各使用一张 RTX 4090。303214.0 调整了显存分配器并分块计算交叉熵，处理 99 条训练样本、50 个微批次，完成 13 次 AdamW 更新，在第 5、10、13 步评估。作业在保存合并权重时失败。303481.0 从第 13 步检查点续跑，完成 LoRA 合并及推理，生成一条非空回复。检查点的 10 个文件均与续跑前的哈希一致，输出清单列出 4 个合并分片。缺少同一次完整 pytest 的 JUnit、回执和工作进程证据，不计入通过数。

<a id="gemma3-306559"></a>

### Gemma 3 1B · test_llm.py::test_gemma3

[模板验收](../support/evidence/f-astra3-gemma3-llm-profile-20261219.md) · 247822.0 和 278070.0 各自通过 Swift 与 Jinja 的原始相等断言。下方跨后端分数检查未通过。

[306559.0](../support/evidence/gemma3-turns-306559.json) 使用一张 RTX 4090，执行失败。两端各自使用 Swift 和 Jinja 时，输入词元和回复均一致。原生 PyTorch 首轮 16 步的最高分词元一致，但两个模板的 4,194,304 个分数中有 1,832,069 个超差。第二轮 128 步的原生分数数组全部一致。

跨框架比较时，第二轮回复不同。历史记录中，输入前缀一致的 108 步共有 28,311,552 个分数，其中 14,491,849 个超差。候选数组未留存，无法独立重算超差数量。原因尚未确定，未计入验收。

[CUDA 13 候选 318867.0](../support/evidence/gemma3-cuda13-318867.json) 使用 FP32 SLEEF 初始化后，343 项状态均与原生一致。作业超时前只记录了两份分数数组，均与上次候选逐字节一致。L2 未完成。

复核首轮 Swift 前两步，每步 262,144 项，分别有 173,279 和 177,709 项超差。仅看原生 Swift 与 Jinja 分数逐位相同的位置，候选仍有 19,433 和 24,958 项超差。两步最高分词元均一致。原生 Jinja 仅用于分析模板差异。

<a id="janus-316591"></a>

### Janus-Pro-1B

[`test_deepseek_janus_pro_gene`](../support/evidence/f-astra3-janus-profile-20261218.md) 两个词元均一致。316432.0、316437.0 和 316591.0 复核的 204,800 个分数中有 41 个超差，未计入 L2。

[三次候选补测](../support/evidence/janus-variants-322076.json) 的两个词元均与原生一致。CUDA 13（318715.0）、关闭 BF16 低精度归约（320939.0）和标准 FlashAttention 入口（322076.0）分别有 2,592、2,641、780 项分数超差。原候选的超差数量仍最少（41 项），均未通过 L2。

<a id="prefix-scores-312319"></a>

### 同一输入前缀下的分数对照

[CodeGeeX4 模板验收](../support/evidence/e-astra2-codegeex4-profile-20261218.md) 仅覆盖两种模板的原始流程。两端 Jinja 回复均达到生成上限。

[八轮归档请求](../support/evidence/prefix-scores-312319.json) 共覆盖 311 个输入前缀一致的生成步骤。每个作业使用一张 RTX 4090。八轮在生成首个词元时均有分数超出诊断阈值。仅 CodeGeeX4 第二轮的第 8 个词元出现最高分预测分歧，该轮对照止于此处。三项均未通过 L2。

| 模型 | 原生 → 候选 | 超出诊断阈值的分数 / 可比分数 |
|---|---|---:|
| Yi-VL-6B | 312050.0 → 312319.0 | 1,434,798 / 8,896,000 |
| CodeGeeX4 | 312408.0 → 312409.0 | 5,317,579 / 23,793,664 |
| Valley-Eagle-7B | 312834.0 → 312909.0 | 986,395 / 2,275,185 |

FP64 诊断统计满足 `abs(候选 − 原生) > 0.01 + 0.01 × abs(原生)` 的分数。表中的 Valley 结果来自下方图像补测之前的运行。

[CodeGeeX4 的 CUDA 13 对照](../support/evidence/codegeex4-318809.json) · 318809.0 复用原生 312408.0。284 项模型状态和四次请求中的三次回复相同。第二次回复的首次分歧从第 8 个词元推迟到第 26 个。对照相同的 157 步，23,793,664 个分数中超出诊断阈值的数量从 5,317,579 增至 5,416,233。L2 仍未通过。

<a id="gpt-oss-check-313733"></a>

### GPT-OSS-20B · MXFP4

CUDA v2 仅验收最终消息中的身份回复断言，未验证通用量化质量。

[原生 313435.0 与候选 313733.0](../support/evidence/a-gpt-oss-profile-313733.md) 的 128 个生成词元均相同。原 FP32 比较在 25,739,264 个分数中标出 9,916,611 项超差。按上方 FP64 公式复核，其中 2,978 项恰好位于容差边界，仍有 9,913,633 项超差。最大绝对差为 4.859375，出现在第 80 步。L2 仍未通过。

[离线重编](../support/evidence/gpt-oss-check-313733.json) 逐字节复现了归档的 8 个 SM89 二进制文件。原生的四种矩阵乘内核各有 72 条 PTX 异步拷贝指令，候选均为 0 条。在保留 8 项原生参数属性的对照中，仅移除内积维度 K 的整除信息，72 条指令就全部消失。静态指令数无法证明实际耗时或解释分数差异。

[候选 319859.0](../support/evidence/gpt-oss-rms-319859.json) 在单张 RTX 4090 上调用 GPT-OSS 原有的 RMSNorm 前向方法。460 项模型状态和 128 个生成词元均与原生 313435.0 一致。按原 FP32 口径，25,739,264 个分数中超差项降至 9,268,067。FP64 复核仍有 9,265,725 项超差。最大绝对差增至 5.13427734375，出现在第 80 步。L2 仍未通过。

<a id="qvl-lmdeploy-311553"></a>

### Qwen-VL-Chat · LMDeploy

[CUDA v2 回执](../support/evidence/qvl-numbered-324222.json) 按原例验收各端管线与 Swift 图像描述相等。原生 311553.0 和候选 311520.0 均在 qh10 通过原始 pytest。两端均识别出灰白小猫，原生另提到蓝眼睛。324214.0 导入失败后，候选 324222.0 在 qh04 复用原缓存，仅补测恢复图片编号的管线。285 个输入词元、14 个生成词元和全部有限分数均与已存 Swift 路径一致。各步使用单张 RTX 4090，候选零回退。补测不新增 pytest 次数或跨端数值通过记录。原例无训练、恢复或性能要求。

[归档分数](../support/evidence/qvl-lmdeploy-311553.json) 来自 `test_lmdeploy_vlm.py::test_qwen_vl` 的原生 311553.0 和候选 311520.0，各使用一张 RTX 4090。两端配置不同。Swift 路径的输入词元和图像区间一致，前 12 个生成词元相同，第 13 个不同，因此只比较到第 13 步。按上方 FP64 公式，超差分数为 1,210,165 / 1,975,168，首步即有 118,577 项超差。管线路径两端输入分别为 285 和 280 个词元，未纳入比较。跨框架 L2 仍未通过。

<a id="valley-image-318087"></a>

### Valley-Eagle-7B

[历史配置](../support/evidence/f-astra3-valley-image-profile-20261219.md) · 277521.0 / 277776.0

[原例 CUDA 记录](../support/evidence/prefix-scores-312319.json) · `tests/test_align/test_template/test_vision.py::test_valley` 按 v2 验收修复配置。独立原生 312834.0 在 qh08、候选 312909.0 在 qh15 各用一张 RTX 4090 通过 pytest。两端均完成问候并识别出小猫。1,187 项状态、输入及 15 个生成词元相同，每端 2,275,185 个分数全部有限，候选回退为零。原函数返回文本，没有分数断言。额外分数对照仍未通过。训练、恢复和性能均不适用。

[图像评分记录](../support/evidence/valley-image-318087.json) 复用原生 312834.0。317952.0 采集首轮回复后因缺视觉内核失败。318087.0 复用首轮回复，加载 96 和 128 维 BF16 模板，仅运行图像请求。每步各用一张 RTX 4090。1,187 项状态和两轮回复均相同。按 FP64 诊断口径，两轮分别有 313,284 / 1,213,432 和 522,078 / 1,061,753 个分数超差。分步结果不计 L2 通过。

### DeepSeek-R1-Distill-Qwen-1.5B

[模板修复及数值对照](../support/evidence/e-astra3-deepseek-r1-profile-20261217.md) · 274291.0 通过模板断言。327121.0 与 306558.0 原生阶段保存的 47,100,160 个分数完全一致。旧候选失败记录保留。

### InternLM-Chat-7B

[默认模板](../support/evidence/e-astra2-internlm-chat7b-profile-20261217.md) · 原生 253519.0 与候选 274437.0 完成两轮对话，327087.0 使用传统缓存补采回复。仅验收修复配置下的模板功能。

### InternLM3-8B

[ChatML 模板修复](../support/evidence/e-astra2-internlm3-profile-20261217.md) · 原生 253709.0 与 Jittor 274404.0 各自通过 Swift 与 Jinja 回复相等断言。326918.0 补采时，两端均说明看不到图片并请求描述，措辞有差异。未计数值或性能通过。

### MiniCPM4-0.5B

[MiniCPM4 修复模板](../support/evidence/e-astra3-minicpm4-profile-20261217.md) · 324267.0 (cscg-qh04) / 274291.1 (cscg-qh09)。双端各自通过 Swift 与 Jinja 回复相等断言。两端请求补充信息的措辞不同。未修复模板 304618.0 失败。未计数值和性能通过。

<a id="telechat2-318125"></a>

### TeleChat2-7B-32K

[固定源码 pytest 回执](../support/evidence/e-astra2-telechat2-profile-20261219.md) · 324246.0 (cscg-qh04) / 318125.0 (cscg-qh17)。两端 Swift 和 Jinja 均回复相同问候。两次独立数值对照仍未通过。

此前的候选运行 [318125.0](../support/evidence/telechat2-318125.json) 在单张 RTX 4090 上通过原模板断言。沿用加载器修复和 FP16，仅在推理时关闭自动图回放，无逐层观测。Swift 与 Jinja 的 21 个输入词元、9 个生成词元逐项相同，后端回退为零。回复与带观测的 279415.0 一致。本次功能测试未检查中间值或原生分数。固定版和性能统计不变。

[FP16 分数对照](../support/evidence/telechat2-l2-318178.json) 未通过 L2。原生 318177.0 使用 FlashAttention 2.8.3.post2，历史功能测试使用 2.8.4。两端各用一张 RTX 4090，303 个参数均与转换后的权重一致。候选 318178.0 记录了类型转换溢出警告，采集的分数全部有限。两条模板各 9 个生成词元均相同。每条模板从首个词元开始出现超差，1,179,648 个分数中有 678,243 个超差，最大绝对差为 0.03125。

[FP16 有序 RMSNorm](../support/evidence/telechat2-ordered-318836.json) 仍未通过 L2。候选 318836.0 复用原生 318177.0 的分数。两种模板的词元和回复均与原生一致。每种模板的 1,179,648 个分数中有 688,025 个超差，比 318178.0 多 9,782 个，最大绝对误差为 0.0361328125。日志有类型转换溢出警告，全部分数均为有限值。

[Megrez-3B-Omni](../support/evidence/f-astra3-megrez-omni-profile-20261218.md) · 276893.0 和 277131.0 均通过图像与音频联合输入的 99 字全文断言。独立分数对照超时。

### 按配置验收的 CUDA 视觉单测

每个 Step 使用一张 RTX 4090。跨端对照范围为 Swift 日志中的回复。仅按原例验收，未计模型 L2、训练或性能。

| 用例 | 原生 | Jittor | 原例核查 | 跨端回复相同 |
|---|---|---|---|---|
| [test_glm_ocr](../support/evidence/f-astra3-glm-ocr-profile-20261220.md) | 281890.0 (qh06) | 282807.0 (qh04) | 424 字符全文 · Transformers 5.1.0 | 是 |
| [test_paligemma2](../support/evidence/f-astra3-paligemma2-profile-20261220.md) | 281911.0 (qh06) | 281915.0 (qh06) | 275 字符全文 · Transformers 4.47.1 | 是 |
| [test_paddle_ocr_1_5](../support/evidence/f-astra3-paddleocr-vl15-profile-20261220.md) | 281891.0 (qh11) | 282659.0 (qh04) | 453 字符全文 · Transformers 5.0.0 | 是 |
| [test_gemma3n](../support/evidence/f-astra3-gemma3n-profile-20261220.md) | 282507.0 (qh04) | 282962.0 (qh04) | 带只读钩子的 200 字符前缀。无钩子 282934.0 失败 · Transformers 4.56.1 | 否 |
| [test_deepseek_ocr_2](../support/evidence/f-astra3-deepseek-ocr-2-profile-20261218.md) | 276101.0 (qh04) | 276486.0 (qh04) | OCR 全文 415 字符 | 是 |
| [test_gemma3_vision](../support/evidence/f-astra3-gemma3-vision-profile-20261218.md) | 276152.0 (qh04) | 276281.0 (qh06) | 两模板前 80 字符与原文一致 | 否 |
| [test_gemma4](../support/evidence/f-astra3-gemma4-vision-profile-20261218.md) | 276674.0 (qh06) | 277336.0 (qh04) | 打印幼猫描述，无相等断言 | 否 |
| [test_interns1](../support/evidence/f-astra3-intern-s1-mini-profile-20261218.md) | 276181.0 (qh04) | 276401.0 (qh04) | 运行两模板，原断言比较默认回复和加上 `<think>` 前缀的 HF 回复 | 是 |
| [test_llava](../support/evidence/f-astra3-llava-next-profile-20261218.md) | 276932.0 (qh06) | 277314.0 (qh04) | 完成带图追问并描述小猫，无相等断言 | 是 |
| [test_llava_hf](../support/evidence/f-astra3-llava-hf-profile-20261218.md) | 276791.0 (qh06) | 277165.0 (qh06) | 两模板的 26 字符回复一致 | 是 |
| [test_llava_onevision1_5](../support/evidence/f-astra3-llava-onevision-15-profile-20261218.md) | 276302.0 (qh04) | 276722.0 (qh06) | 两模板的 605 字符回复一致 | 是 |
| [test_medgemma3_vision](../support/evidence/f-astra3-medgemma3-vision-profile-20261219.md) | 276373.0 (qh04) | 277723.0 (qh06) | 两模板的 557 字符回复一致 | 是 |
| [test_minicpmv](../support/evidence/f-astra3-minicpm-v-4-profile-20261218.md) | 276115.0 (qh04) | 276631.0 (qh06) | 前 100 字符与原文一致 | 否 |
| [test_ovis1_6_llama3](../support/evidence/f-astra3-ovis16-siglip-profile-20261219.md) | 278205.0 (qh15) | 278902.0 (qh06) | 默认回复全文 70 字符，另运行 Jinja | 是 |
| [test_paligemma](../support/evidence/f-astra3-paligemma-profile-20261218.md) | 276173.0 (qh04) | 276321.0 (qh04) | 猫类别与四个位置标记全文一致 | 是 |
| [test_phi3_vision](../support/evidence/f-astra3-phi35-vision-profile-20261218.md) | 276141.0 (qh04) | 276841.0 (qh06) | 两模板均完成幼猫问答，无相等断言 | 否 |
| [test_phi4_vision](../support/evidence/f-astra3-phi4-vision-profile-20261219.md) | 276767.0 (qh09) | 278044.0 (qh06) | 图片描述和音频转写全文均通过 | 是 |
| [test_sailvl2](../support/evidence/f-astra3-sailvl2-cudnn19-profile-20261219.md) | 278138.0 (qh04) | 278472.0 (qh09) | 回复包含原例指定段落 | 否 |
| [test_sensenova_si](../support/evidence/f-astra3-sensenova-si-profile-20261218.md) | 276959.0 (qh06) | 277333.0 (qh04) | 两模板的 7 字符回复一致 | 是 |
| [test_doc_owl2](../support/evidence/f-astra3-docowl2-attention-profile-20261219.md) | 278338.0 (qh04) | 278567.0 (qh09) | 先做文本问答，六页输入的 450 字符全文断言通过，视觉注意力按四个裁块分批 | 是 |
| [test_keye_vl](../support/evidence/f-astra3-keye-vl-profile-20261219.md) | 277854.0 (qh06) | 277911.0 (qh06) | 双图视觉 SDPA。两端分别通过默认模板与 Jinja 相等断言，均区分小猫和羊群，跨端措辞不同 | 否 |
| [test_keye_vl_1_5](../support/evidence/f-astra3-keye-vl-15-image-profile-20261219.md) | 276045.0 (qh06) | 278096.0 (qh04) | 候选使用视觉 SDPA，单图前 200 字符与原断言一致 | 是 |
| [test_mplug_owl3](../support/evidence/f-astra3-mplug-owl3-profile-20261219.md) | 276839.0 (qh06) | 277572.0 (qh04) | 候选兼容未创建的钩子表，两模板的 10 字符回复一致 | 是 |
| [test_glyph](../support/evidence/f-astra3-glyph-profile-20261219.md) | 277580.0 (qh04) | 277890.0 (qh04) | 禁用思考时按分词器补齐一次 /nothink。两端各自的双图模板回复相等，跨端措辞不同 | 否 |
| [test_qwen2_5_vl_batch_infer](../support/evidence/f-astra3-qwen25-vl-batch-profile-20261219.md) | 277556.0 (qh04) | 277951.0 (qh06) | 两端按处理器默认帧率运行，批量图片与视频回复分别匹配各自的直接生成。跨端图片描述有差异 | 否 |

### 其他 CUDA 复核

[InternVL3-8B](../support/evidence/b-astra2-internvl3-8b-profile-20261218.md) · 249391.0 / 277208.0。两端两套模板的带图追问均返回相同的 48 字符。

[Qwen3-VL-4B](../support/evidence/f-astra3-qwen3-vl-profile-20261218.md) · 271505.0 / 276128.0。各端默认模板、Jinja 与 HF 回复相等，跨端措辞不同。

[HunyuanOCR](../support/evidence/f-astra3-hunyuanocr-profile-20261218.md) · 275348.0 / 275444.0。两端两套模板的 266 字回复相同，仅验收限定配置的文本断言。

[UI-TARS](../support/evidence/f-astra3-ui-tars-profile-20261218.md) · 275432.0 / 275619.0。两端两套模板的回复均为点击 (246, 113)，仅验收限定配置的文本断言。

[Qwen2.5-VL 视频](../support/evidence/cuda-unit-312953.md) · 307014.0 / 312953.0。双端全文断言通过。324037.0 与 324056.0 核对全部 824 个源张量。未使用的语言缓存有差异，不计全序列分数通过。

[DeepSeek-OCR](../support/evidence/f-astra3-deepseek-ocr-profile-20261219.md) · 274299.0 / 277991.0。双端均使用 FlashAttention 2，全文 420 字与原断言一致，仅验收限定配置的文本断言。

[Ovis2](../support/evidence/f-astra3-ovis2-ordered-rms-profile-20261219.md) · 278141.0 / 278701.0。两端使用数学 SDPA，前 200 字符与原断言一致，仅验收限定配置的文本断言。

[dots.ocr](../support/evidence/f-astra3-dots-ocr-profile-20261218.md) · 275359.0 / 275802.0。两端各自的两套模板回复相同，跨端回复不同，仅验收限定配置的文本断言。

[Unlimited-OCR](../support/evidence/f-astra3-unlimited-ocr-profile-20261219.md) · 275395.0 / 278000.0。双端均打印识别文本并在第六个框内达到原生成上限。仅验收原打印用例。

[Janus-Pro-7B](../support/evidence/f-astra3-janus-pro-cu13-profile-20261219.md) · 278103.0 / 278399.0。双端均使用数学 SDPA，全文 114 字符与原断言一致，仅验收限定配置的文本断言。

<a id="chatglm4-317620"></a>

### ChatGLM4

[工具调用与模板对照](../support/evidence/chatglm4-317620.json) 每步各用一张 RTX 4090。原生 317551.0、317540.0 因空缓存失败，改用模型自行创建的元组缓存后，317620.0、317621.0 完成评分。工具调用候选 317550.0 两轮消息和 70 个词元一致，10,608,640 个分数中 6,166,719 个超差。模板候选 317539.0 未通过原断言，Swift 与 Jinja 在第二轮第 32 个词元分歧。两项均未通过 L2。

[固定版模板验收](../support/evidence/e-astra2-chatglm4-profile-20261218.md) · 324054.0 (cscg-qh10) / 317820.0 (cscg-qh04)。双端均通过原断言。两端均请求图片描述，第二轮措辞存在差异。

[BF16 模板补测](../support/evidence/chatglm4-317820.json) 在单张 RTX 4090 上通过原断言。317820.0 保留旋转缓存和 TorchScript 适配，使用 1024 线程、共享归约模式 2 并关闭延迟执行。Swift 与 Jinja 的 56 组分数逐值相同。与原生 317621.0 比较，第二轮第 32 个词元不同，共同前缀下 14,548,992 个分数中有 7,278,364 个超差。固定版和 L2 通过数不变。

[CUDA 13 模板数值对照](../support/evidence/chatglm4-318770.json) · 候选 318770.0 复用原生 317621.0，单张 RTX 4090，零回退。使用 cuBLAS 13.1.0.3 和无损 BF16 旋转位置缓冲区转换后，Swift 与 Jinja 共 110 个生成词元及两轮回复均一致。16,670,720 个分数中有 7,641,714 个超差，最大绝对差 0.296875。L2 仍未通过，未重跑原例。

[工具调用 318895.0](../support/evidence/chatglm4-agent-318895.json) 使用单张 RTX 4090 和共享归约。前 18 个生成词元与原生 317620.0 一致。第 19 个词元起发生分歧，原生调用 weather 查询两座城市，候选调用 realtime_aqi 只查北京。19 个可比步骤中，2,879,488 个分数有 1,579,578 个超差。第二轮输入不同，L2 未通过。

<a id="mimo-317410"></a>

### MiMo-7B-RL-0530

[固定版模板验收](../support/evidence/e-astra2-mimo-profile-20261218.md) · 324041.0 (cscg-qh06) / 317410.0 (cscg-qh15)。双端均通过原断言。两端均在思考段达到 128 词元上限，未验证最终回答。

[候选 317410.0 和原生评分 317411.0](../support/evidence/mimo-scores-317410.json) 各用一张 RTX 4090。固定版 BF16 候选通过 Swift 与 Jinja 回答一致的原断言，零回退。复用原生 253602.0。451 个参数一致。两种模板的首轮 128 步分数均逐值相同。第二轮各有 12 步前缀相同，其中 1,820,160 个分数有 979,685 个超差，第 12 个生成词元分歧。L2 未通过。

[第二轮补测](../support/evidence/mimo-split-318738.json) · 318738.0 使用单张 RTX 4090、CUDA 13.0 和 cuBLAS 13.1.0.3，回退 0 次。两种模板均复用已核验的对话和全部 168 个输入词元。第二轮 38,830,080 个 BF16 分数与原生 317411.0 逐值相同。合计 317410.0 的首轮，两种模板共 512 步、77,660,160 个分数全部一致。两轮候选配置不同，固定版 L2 计数不变。

[CUDA 13 同配置对照](../support/evidence/mimo-cu13-318948.json) · 首轮 318948.0 与第二轮 318738.0 各用一张 RTX 4090，实际加载的四个 Jittor 与 FlashAttention 动态库一致，均无回退。首轮回复与第二轮使用的历史消息一致。两种模板共 77,660,160 个 BF16 分数与 317411.0 逐值一致。历史原生 253602.0 将两条导入和日志初始化移至模块作用域，辅助函数与测试函数的语法树均与固定版一致。保留此前的数值失败，分轮补测未改变固定版计数。

[MiMo 同卡计时](../support/evidence/mimo-timing-322364.json) · 322364.0 在同一张 RTX 4090 上依次运行两端。每个样本合计 Swift 和 Jinja 两套模板的双轮同步耗时，排除加载。每端预热 2 次、计时 5 次，原生与候选中位数分别为 12.3805 秒和 19.5195 秒，耗时比 1.577。含加载期每 100 毫秒采样的显存峰值分别为 15516 和 15658 MiB，比值 1.009。每端 28 次请求的输入与生成词元均与归档一致，候选零回退。CUDA 13 修复配置满足 3 倍耗时、2 倍显存限值，固定版计数不变。

[CUDA 13 默认 packed 入口](../support/evidence/mimo-direct-322391.json) · 322391.0 在一张 RTX 4090 上复用第二轮 168 个提示词元及原生 317411.0。两套模板均在第 12 步选词分歧。比较至该步，每套模板 1,820,160 个分数中有 933,486 个超出 BF16 容差，首步最大绝对差已达 0.5。实际加载的四个库与 318738.0 一致，物理卡不同。此前逐值一致的结论仅适用于预填充与解码分开分派的配置，验收计数不变。

[MiMo 方阵因果预填充](../support/evidence/mimo-packed-323521.json) · 323521.0 在 CUDA 13 的直接 packed 路径复用 King-Wood-Shen/jittor 提交 873ab3b 的 Guard 分块修复。单张 RTX 4090 上，两套模板第二轮各 128 个词元和全部 38,830,080 个 BF16 分数均与原生 317411.0 逐值一致。回退 0 次，显存采样峰值 15,662 MiB。本次仅验第二轮，其他配置的首轮评分和计时单列。

[MiMo 两轮分数对照](../support/evidence/mimo-packed-323539.json) · 323539.0 补齐 323521.0 同一直接 packed 修复配置的首轮。两次各用一张 RTX 4090，四个加载库的摘要一致，首轮回复与第二轮输入历史一致。Swift 和 Jinja 两套模板共 512 个生成词元及 77,660,160 个 BF16 分数与原生 317411.0 逐值一致。两轮分别运行，固定版验收计数不变。

[MiMo 直接 packed 同卡计时](../support/evidence/mimo-timing-323546.json) · 323546.0 在同一张 RTX 4090 上依次运行两端。每个样本合计 Swift 和 Jinja 两套模板的双轮同步耗时，排除加载。每端预热 2 次、计时 5 次，原生与候选中位数分别为 12.6869 秒和 20.4294 秒，耗时比 1.610。含加载期每 100 毫秒采样的显存峰值分别为 15516 和 15658 MiB，比值 1.009。每端 28 次请求的输入与生成词元均与归档一致，候选零回退。复用 Guard 预填充修复的 CUDA 13 配置满足 3 倍耗时、2 倍显存限值，固定版计数不变。

<a id="offload-314602"></a>

### MiniCPM-V 2.5

[`test_minicpmv_2_5`](../support/evidence/cuda-unit-314602.md) 修复配置功能通过。314545.0 和 314602.0 各用一张 RTX 4090，独立对照 316273.0 和 316274.0 的 64 个词元均一致，分数有差异。[原生 317251.0](../support/evidence/minicpmv25-scores-317251.json) 与 316274.0 统一使用 V1、Triton 注意力和同步调度后，64 个词元仍一致，8,208,384 个分数中的超差项从 6,919 降至 3,409。两次原生运行之间有 3,291 个分数超差。在两次原生分数完全相同的 1,157,251 个位置中，候选仍有 7 个超差。L2 未通过，按 v2 验收限定配置文本原例。

[MiniCPM-V 2.5 分数对照](../support/evidence/minicpmv25-variants-320386.json) · 以 317251.0 为参照，视觉 SDPA（318967.0）有 4,961 项超差，视觉 GELU 使用 FP32 中间计算（319739.0）有 3,574 项超差。CUDA 13 复测（320386.0）与基线分数逐值一致。四组候选共同超差 61 项，其中 3 项对照 316273.0 时四组也都超差。L2 未通过。

<a id="candidate-314744"></a>

### Keye-VL-8B-Preview

[`test_keye_vl`](../support/evidence/cuda-unit-314744.md) 候选修复配置 314744.0 单张 RTX 4090 通过。原生 314626.0 文本断言失败。[原生 316921.0](../support/evidence/cuda-unit-316921.json) 采用 V1、Triton 注意力和同步调度，在单张 RTX 4090 上通过原前 200 字符断言，显存峰值 14880 MiB。双端修复配置功能通过。[分数对照 317108.0 和 317109.0](../support/evidence/keye-scores-317108.json) 的 64 个生成词元均相同。从首步开始超差，9,723,904 个分数中有 4,002,253 个超出阈值，最大绝对差 0.75。L2 未通过，按 v2 验收限定配置文本原例。

[视觉注意力与位置嵌入](../support/evidence/keye-vision-319017.json) · 两次补测各用一张 RTX 4090。318992.0 的 9,723,904 个分数与候选 317109.0 逐值一致。319017.0 恢复 BF16 位置嵌入后，FlashAttention 的实际调用也随之变化。以原生 317108.0 为准，前 30 步有 686,838 项恢复到阈值内，750,905 项新超差。第 30 步词元 279 超过 803，未出现并列。L2 未通过。

<a id="reward-contract-305037"></a>

### 奖励模型断言

[上游 fc10c3e](https://github.com/modelscope/ms-swift/commit/fc10c3e077f2619874f6788b7b09e141561fc09e) 将响应内容从 `str(pred)` 改为 `pred`。固定版 ff512877 的 `test_llm.py` 中四个用例仍要求字符串。[八个历史单卡步骤](../support/evidence/reward-contract-305037.json)表明，仅转换格式无法恢复实测目标分数。通过计数不变。

- `test_internlm2_reward` 原生 247787.0 得到 0.489501953125。转换为字符串后，原生 304488.0 与候选 305037.0 的输入和掩码一致，仍均未命中 0.48681640625。对 248399.0 保存的向量，仅改变 FP32 加法次序无法弥合 11 个 FP16 表示间隔。
- `test_qwen2_5_prm` 原生 278942.0 的两个模板返回相同列表，后三项与断言的差值为 −0.00390625、+0.00390625、+0.00390625。
- `test_skywork_reward` 的 253652.0 使用移动了导入位置的历史文件，两项均低 0.125。诊断 253664.0 和 253805.0 也未命中。这里未对 Skywork 或 PRM 的候选端作判定。
- `test_qwen2_reward` 要求两个不同的字符串。[离线输入对照](../support/evidence/qwen2-reward-inputs.json) 重建出历史 Swift 模板的 425 个词元和 Jinja 模板的 426 个词元。[ChatML 结束符变更](https://github.com/modelscope/ms-swift/commit/0b6aee8639a7438e763912684ec702d41f2bba3f)后，两端两种模板的 426 个词元 ID 和注意力掩码均相同，末位是换行符。未运行 72B 模型。

<a id="minicpmo-video-314742"></a>

### MiniCPM-o 2.6 · test_minicpmo_2_6_video

[原生 314741.0 与候选 314742.0](../support/evidence/minicpmo-video-314742.json) 各使用一张 RTX 4090，权重暂存预算为 9 GiB。两端均未通过原文精确匹配断言。离线预处理的 83 个提示词元、10 帧视频和 30 个图像切片全部一致。期望文本和两份回复重编码后均为 64 个词元。原生从第 12 个重编码词元、候选从第 21 个开始偏离，均早于长度上限。两端语言注意力后端不同，差异原因仍待定位。

<a id="candidate-314748"></a>

### MiniCPM-V 2.6

[`test_minicpmv_2_6`](../support/evidence/cuda-unit-314748.md) 候选修复配置 314748.0 单张 RTX 4090 通过。原生 314338.0 和 316492.0 文本断言失败。原生 321231.0 采用 MATH 视觉注意力后单卡通过。两端 64 个词元相同，1,362,741 个分数超差，按 v2 验收限定配置文本原例。

<a id="offload-315396"></a>

### GLM-4V-9B

[`test_glm4v`](../support/evidence/cuda-unit-315396.md) 修复配置功能通过。315125.0 和 315396.0 各用一张 RTX 4090，独立对照 316066.0 / 315929.0 在第 51 个词元首次分歧，数值 L2 未通过。核对修复后的输入路径后，按 v2 验收限定配置的原例回复。

[同配置 V1 对照](../support/evidence/glm4v-v1-319512.json) · 原生 319512.0 与候选仍在第 51 步首次分歧，候选两项最高分并列。L2 未通过。

<a id="offload-315450"></a>

### Qwen2.5-Omni

[`test_qwen2_5_omni`](../support/evidence/cuda-unit-315450.md) 修复配置功能通过。314248.0 和 315450.0 各用一张 RTX 4090，独立对照 316067.0 / 316017.0 在第 13 个词元首次分歧，数值 L2 未通过。核对修复后的输入路径后，按 v2 验收限定配置的原例回复。

[视觉 SDPA 对照](../support/evidence/omni-sdpa-319002.json) · 候选 319002.0 使用单张 RTX 4090，零回退。两版候选在第 13 步均选中词元 323，原生选中 11。与 316067.0 比较，1,976,832 个分数中超差数从 1,124,801 增至 1,338,765。离线回放的 BF16 视频图块与旋转编码逐值一致。投影的 13,777,920 项中有 6,689 项不同，均在阈值内，尚无法解释 CUDA 分歧。L2 未通过。

[同步 V1 对照](../support/evidence/omni-v1-319431.json) · 原生 319431.0 与候选 316017.0 在第 27 个词元首次分歧，候选两项最高分并列。L2 未通过。

[SDPA 分数复核](../support/evidence/omni-runtime-320500.json) · 候选 320500.0 与原生 319431.0 在第 13 步首次分歧。候选的词元 11 和 323 并列最高，最终选中 11。前 13 步共 1,976,832 个分数，超差数从旧候选 319002.0 的 1,012,863 增至 1,053,611。L2 未通过。

<a id="offload-315681"></a>

### Qwen2-Audio

[`test_qwen2_audio`](../support/evidence/cuda-unit-315681.md) 修复配置功能通过。315541.0 和 315681.0 各用一张 RTX 4090，独立对照 316111.0 和 316112.0 的 17 个词元一致，分数有差异，数值 L2 未通过。按 v2 验收限定配置的原例回复。

[统一 V1 配置的对照](../support/evidence/audio-v1-319426.json) · 原生 319426.0 与候选的 17 个词元一致，2,652,544 个分数中有 1,283,823 个超差。

[候选 320473.0](../support/evidence/audio-runtime-320473.json) 与同一原生参考的 17 个词元一致。超差项降至 986,040，最大绝对误差升至 0.5，L2 仍未通过。

<a id="offload-319377"></a>

### Kimi-VL-A3B-Instruct

[`test_kimi_vl`](../support/evidence/cuda-unit-319377.md) 修复配置功能通过。315247.0 和 319377.0 各用一张 RTX 4090，原生 319395.0 与候选 319392.0 在第 50 个词元首次分歧。原生 319416.0 同样展开键值后，64 个词元均与候选一致，L2 未通过，按 v2 验收限定配置的原例回复。

<a id="offload-320740"></a>

### GLM-4.1V · vLLM

[`test_glm4_1v`](../support/evidence/cuda-unit-320740.md) 修复配置 314868.0 与 320740.0 各用一张 RTX 4090 通过，完整回复及两个位置网格一致。统一 V1 后端的逐词元 L2 未通过，首次选词分歧在第 64 步。按 v2 验收限定配置的原例回复。

[四组候选分数对照](../support/evidence/glm41-variants-321033.json) · 四组候选的前 63 个词元均与原生 320776.0 一致，第 64 步均选中 13，原生选中 323。该步这两个词元的分数均在容差内，但仅首步就有 45,869 个位置在四组中均超差。64 步合计，基线 320777.0 超差最少。L2 未通过。

<a id="vl-deploy-314030"></a>

### Qwen2-VL 部署修复配置

[`test_vllm_vlm`](../support/evidence/cuda-unit-314030.md) 在 313761.0 和 314030.0 各使用一张 RTX 4090，功能通过。流式回复从第 7 个词元开始不同。按 CUDA v2 仅计限定接口 L1。[取分复核](../support/evidence/qwen2-vl-cache-330175.json)证实两端均命中 736 个缓存词元。

[V2 分数复核](../support/evidence/qwen2-vl-v2-318315.json) 复用原生输出。候选 318315.0 使用一张 RTX 4090。非流式 26 个词元一致，流式第 7 步分歧。离线回放使用相同噪声时，前两名分差 1.125 与 1.250 分处采样分界 1.146924 两侧，选词随之改变。运行时随机数未采集。引擎初始化耗时 301.66 秒，两次请求合计 5.82 秒。L2 仍未通过。

[V2 同配置对照](../support/evidence/qwen2-vl-v2-319644.json) · 原生 319644.0 复用候选 318315.0 的分数。两端各用一张 RTX 4090，均采用 eager 模式、Triton 语言注意力和同步调度。非流式 26 个词元和流式 24 个词元全部一致，流式第 7 步都选择“图片”。50 个位置中有 5 个位置的前五项集合不同，245 个共有项的对数概率最大绝对差为 0.331790。保留原始 pytest 结果，L2 仍未通过。

[QuickGELU 精度复核](../support/evidence/qwen2-vl-quickgelu-319688.json) · 候选 319688.0 使用一张 RTX 4090，视觉激活函数仅在输出时舍入到 BF16，50 个生成词元仍与原生 319644.0 相同。按三次运行前五项中共有的 241 个分数计算，对数概率平均绝对差从 318315.0 的 0.069482 增至 319688.0 的 0.087791。保留原候选，L2 仍未通过。

<a id="astra3-repaired-templates"></a>

### CUDA 模板修复配置

下列功能验收使用独立修复版本或运行配置，固定版统计保持不变。

[XComposer 2.5 图像分支](../support/evidence/xcomposer-image-327213.md) · 326912.0 和 327213.0 的 24 个词元相同。该配置排除六项张量，原例仍待验收。

[Phi-4 Mini 对照](../support/evidence/e-astra3-phi4-mini-20261217.md) · Phi-4 的六个分片仅权重就需 27.3 GiB。两项测试的函数体仅模型 ID 不同。test_phi4_mini 的 PyTorch 247748.0 和 Jittor 273882.5 各用一张 RTX 4090，均通过两种模板第二轮回复相等的断言。这份 L1 结果仅在 test_phi4_mini 下计一次，原版 test_phi4 仍待验收。

[Mistral 7B 模板对照](../support/evidence/mistral-7b-328591.json) · test_mistral_small 的 PyTorch 328571.0 和 Jittor 328591.0 各使用一张 RTX 4090、BF16 的 Mistral-7B-Instruct-v0.3 和 mistral_nemo 模板。两端的 Swift 与 Jinja 在两轮中生成的词元均一致，Jittor 零回退。此前使用 llama 模板的 7B 作业 327266.0 失败。原版 24B 仍待验收。

[TeleChat-7B 资源替代](../support/evidence/telechat-7b-328349.json) · test_telechat 的 PyTorch 328343.0 和 Jittor 328349.0 各使用一张 RTX 4090 和 FP16 权重，两端均逐字匹配原断言的 207 个字符。Jittor 回退计数为零，12B 原例仍待验收。

[Qwen 工具调用与 Kimi-Dev 模板替代对照](../support/evidence/template-controls-327676.md) · 两端工具参数一致，Coder 回复在湿度细节上有差异。三项原例仍待验收。

<a id="qwen38-vision-328692"></a>

[Qwen3.8 视觉模板与 0.8B 替代权重](../support/evidence/qwen38-vision-328692.json) · 原生 328192.0 与候选 328692.0 各用一张 RTX 4090。两端各自的 Swift 与 Jinja 回答一致，四次均识别出猫，跨端措辞不同。候选在归一化和线性注意力中局部使用共享内存归约，后端回退为零。27B 原例仍待验收。

[Qwen3.8 文本模板与 0.8B 替代权重](../support/evidence/qwen38-text-327178.md) · 两端三档推理强度编码和加法回复一致。两项 27B 原例仍待验收。

[MedGemma 4B 替代](../support/evidence/medgemma-4b-327205.md) · 两端两套模板的四份回复一致。27B 文本原例仍待验收。

[Intern-S1-mini 视频](../support/evidence/a-interns1-20261219.md) · 原生 276914.0 与 Jittor 278029.0 均描述了坐着的婴儿和书，默认回复与 HF 前缀的原断言通过。仅计同步 CUDA L1。另测的 logits 对照未通过。

[mPLUG-Owl2.1](../support/evidence/cuda-unit-329732.md) · 原生 329591.0 和 Jittor 329732.0 均识别出小猫，13 个词元的回答一致。CUDA L1。

[Step3-VL-10B](../support/evidence/cuda-unit-328676.md) · 修正 BF16 加载后，原生 328375.0 与 Jittor 328676.0 的两套模板均生成相同的 128 词元描述。仅计 L1。

[Llama 3.2 Vision 11B](../support/evidence/cuda-unit-327488.md) · 原生 327454.0 与 Jittor 327488.0 的 Swift 和 Jinja 图像回复均为“这是一只小猫。”。首轮问候措辞跨端有差异。仅计 L1。

[Ovis 1.6 Gemma2](../support/evidence/cuda-unit-327207.md) · 两端各自的 Swift 和 Jinja 回答一致。带图回答原生 318115.0 生成 49 个词元，Jittor 327207.0 生成 44 个。仅计 L1。

[视觉模板词元对照](../support/evidence/vision-template-ids-20261229.md) · 34 个用例的已记录输入 ID 均一致，64 组生成序列有 46 组一致。未增加 L2 通过数。

[Qwen3-VL-4B 图片解码](../support/evidence/qwen3-vl-decode-20261230.json) · 离线重建的 590 个提示 ID 和 3,538,944 个图像值均一致，两端均选择贪心解码。历史 Swift 和 Jinja 记录中，原生与 Jittor 在第 4 个词元分叉（31619 与 3265）。数值验收仍待完成。

[设备和加载记录复核](../support/evidence/vision-template-devices-20261230.json) · 68 个 Step 各用一张 RTX 4090。65 个 Step 的 11,552 条显存采样与分配设备及记录峰值一致，另 3 个 Step 仅核对运行时峰值。两端日志均提示 DocOwl2 全部 32 层的旋转频率、DeepSeek-OCR 和 Unlimited-OCR 的视觉位置 ID 由加载器初始化，仍需核对加载后的值。DotsOCR 两端均提示 SDPA 对滑动窗口的支持受限。

[DeepSeek-VL2 Tiny](../support/evidence/cuda-unit-304709.md) · 原生 318896.0 与 Jittor 304709.0 各用一张 RTX 4090 通过原全文断言，按 v2 验收图片描述。逐词元分数仍待验证。

[DeepSeek-OCR 对照](../support/evidence/cuda-unit-300951.md) · 原生 318831.0 与 Jittor 300951.0 各在单张 RTX 4090 上通过。原例只打印回复。原生 ID 与 Jittor 回复重编码的首处差异在第 21 个词元，按 v2 仅验收打印用例。

[dots.ocr 与 Qwen3-VL-4B](../support/evidence/vision-offline-weights-20261230.json) · 离线加载后，两端分别与归档中的 643 和 713 个参数张量全部一致。每个模型各有一项旋转频率相差 1 ULP。历史 CUDA 输出分别从第 1 和第 4 个词元开始分叉，原因尚未确定。

[Ovis2 视觉头](../support/evidence/ovis2-head-319031.json) · 319031.0 在一张 RTX 4090 上验证独立归一化算子。使用设备 rsqrtf 时，保存的 40 行共 2,621,240 个值全等，改用 FP64 倒根时有 11 项不同。全量 softmax 尚未对齐。

[MiniCPM-o 视频模板](../support/evidence/minicpmo-template-prefix-314041.json) · 313971.0 的两套原生模板回复相同，未通过原文精确匹配断言。314041.0 在第 65 个词元测得实际词元得分 89，预期词元得分 88.5。相同 Q/K/V 下，SDPA 和 eager 注意力的 100,352 个值中有 67,034 个不同，尚不能据此判定文本分叉原因。

[GLM-4.1V 模板输入](../support/evidence/glm41v-template-inputs-20261230.json) · 原始缩放结果有 2,013,898 / 8,128,512 个值不同。隔离配置采用 uint8 抗锯齿缩放并逐轴取整后，Swift 和 Jinja 两套模板的全部像素、1,747 个 ID、掩码、位置和网格均与原生离线结果一致。尚未验证 CUDA 对齐。

[离线位置对照](../support/evidence/vision-position-controls-20261230.json) · DeepSeek-OCR 和 Unlimited-OCR 各自的 2,710 个参数、13 个缓冲区及 257 个位置 ID 在两端加载后均一致。局部位置插值仍分别有 385 和 346 个值不同，独立计算复现了原生位置表。单独运行 DocOwl2 旋转模块时，第二轮提示的 511,744 个 FP16 值中有 10 个不同，涉及第 1、3 页。下标 2,047 之后新增的 44 行全部一致。CUDA 分数仍待核对。

[词嵌入核对](../support/evidence/vision-template-lookups-20261230.json) · GLM-OCR、PaddleOCR-VL-1.5 和 PaliGemma2 按记录的词元读取原权重，复现了原生 CUDA 的全部 30 个采样点的词嵌入摘要。PaddleOCR-VL-1.5 每次处理完整前缀，另两项在预填充后的采样点只处理一个词元。双端离线加载的 1,845 个具名参数张量一致。PaliGemma2 旋转频率存在差异，但 1,028 个提示位置的 BF16 正余弦值均一致。仍需核对 Jittor CUDA 的 logits。

| 模型与证据 | 官方用例 | CUDA Step | 功能验收 | 数值对照 L2（原生 → Jittor） |
|---|---|---|---|---|
| [Janus-Pro-1B (interactive)](../support/evidence/f-astra3-janus-profile-20261218.md) | `test_deepseek_janus_pro_gene` | `275928.0` | 通过 | — |
| [Yi-VL-6B](../support/evidence/f-astra3-yi-vl-profile-20261219.md) | `test_yi_vl` | `277438.0` | 通过 | — |

破折号表示此配置未登记 L2 通过。269091.0 仅复用成功的原生阶段，旧候选失败导致该作业整体失败。

每项使用 1 张 RTX 4090，回退次数均为 0。Janus-Pro-1B 仅验证图文交互完成，未验证文生图或答案正确性。未据此认定数值或性能对齐。

[视频与音频分段验证](../support/evidence/a-video-audio-boundaries-20261222.md) 中，Keye-VL 1.5 编码器 27 层均一致，生成的第 60 个词元首次不同。287350.0 在第 0 帧 pre_norm 首次出现差异。290185.0 的 19 帧归一化均已一致，首差移至第一个线性投影。290390.0 使用 [cuBLASLt 13.1.0 回放](../support/evidence/a-keye-projection-20261223.md)，视频投影全程 78 处观测均一致。292315.0 单卡从像素到投影的 106 处观测均匹配分段归档，双卡整模型仍有差异。Gemma3n 的 287341.0 在投影时显式使用转置存储的输入，首块 28 处观测均一致。291324.0 只改变卷积输出布局就复现了 109359 个投影差值。291820.0 保留 Gemma3n 原始音频块和投影调用，28 处观测均与原生一致。292623.0 第二个音频块的 28 处观测也全部一致。两项 L2 仍待验证。

Gemma3n 在启用只读逐层采集时通过。此前未采集逐层数值的运行未通过前缀断言。

[MiniCPM-V 4.6](../support/evidence/f-astra2-minicpmv46-l2-20261223.md) 在 281061.0 和 291034.0 通过限定配置 CUDA L2。调整单行 RMSNorm 后，两个模板各 128 个生成词元和合计 63,512,064 个分数全部一致。291215 同卡测量中 Swift 和 Jinja 的耗时比分别为 3.590 / 3.941，超过 L4 的 3 倍上限。复用缩放进程后，291439.0 和 291439.1 通过[同卡 L4](../support/evidence/f-astra2-minicpmv46-l4-20261223.md)。

[InternVL2-2B](../support/evidence/g-astra2-internvl2-20261218.md) 和 [InternVL2.5-4B](../support/evidence/g-astra2-internvl25-4b-20261219.md) 分别通过 Swift 单图请求的 CUDA L2。隔离配置对宽度 4096 的 FP16 输入使用 Welford LayerNorm 后，287339.0 和 287340.0 的 6,015,945 和 9,555,462 个生成分数分别逐值一致。

[XComposer2.5 视觉模型加载](../support/evidence/xcomposer-vision-loading-311375.json) · 两次单卡作业均在生成前失败。原生 311375.0 未通过状态有限性检查，候选 311376.0 缺少 CLIP 权重的 meta 加载支持。主权重覆盖 CLIP 的 391 项中的 389 项。余下两个归一化张量在原文件中含 1,269 个无穷值。另用 Transformers 4.56.2 离线缩小复现时，这两个张量未完成初始化。原生 CUDA 日志未指明失败张量，不计通过。

[UI-TARS 输入和旋转位置编码](../support/evidence/ui-tars-input-rotary-20261230.json) · Swift 和 Jinja 均复现了 275432.0 和 275619.0 的 1,513 个提示词元，双端六项输入一致。对提示及推算的后续 74 个解码位置，按模型分段选取的 406,272 个 BF16 正余弦值离线比对全部一致，FP32 有 19,848 项不同。四份归档回复解码后均与原日志全文相同，第 75 个词元为结束符，动作均为点击 (246, 113)。未执行界面操作，CUDA 分数仍待核对。

[Llama 3.2 提示对照](../support/evidence/cuda-unit-311527.md) · CUDA v2 按各端模板相等验收。311348.0 与 311527.0 的首轮输入相差一个日期词元。在 311348.0 内，相同词元和 KV 槽重复计算位置 38 时，49 处张量摘要中有 48 处改变。原生提示 ID 未留存。

[PaliGemma 和 Keye-VL-1.5 离线核验](../support/evidence/vision-offline-checks-276321.json) · PaliGemma 双端的 260 个输入词元、词元类型、掩码和 150,528 个 FP32 图像值一致。276173.0 和 276321.0 归档的 6 个生成词元均解码为预期的猫检测框。Keye-VL-1.5 的 854 个权重张量均为有限值。两项核验均未测量 CUDA 实载状态。

[Keye-VL-1.5 输入](../support/evidence/keye15-template-inputs-20261230.json) · 双端使用原加载器复现了 276045.0 和 278096.0 的 754 个提示词元。掩码、图像网格和 1,714,608 个 FP32 图像值离线比对一致。核验止于历史配置修改视觉注意力之前。

[InternVL2.5 MPO 输入](../support/evidence/mpo1b-template-inputs-20261230.json) · 仅在 1B 图片模型上将旧类型名映射到 `internvl_chat`，双端离线复现了 274612.0 和 279267.0 的两组提示。两个掩码一致，3,010,560 个图像值转为 FP32 后逐项一致。两项输入核验均不改变 CUDA 计数。

<a id="mpo-image-audit-279267"></a>

`274612.0` → `279267.0`

[InternVL2.5 MPO 图像修复配置通过 L2](../support/evidence/f-astra3-internvl25-mpo-image-profile-20261219.md)。两端归档的测试文件均与上游原件一致，包含模型类型别名修复的 25 项输入校验均通过。仅 Jittor 运行目录保留了步骤脚本，尚无法确认整个 Swift 源码目录与固定版一致。[原件复核](../support/evidence/mpo-image-audit-279267.json)确认两端均通过两条原断言，637 个参数与原权重一致。两端各 362 个数组的值全部有限且逐字节一致，含 67 步共 10,162,158 个分数。两段回复独立解码后均符合原断言。图片第 28 步词元 100137 与结束符同为 23.125 分，两端均选 100137。第 38 步结束符领先 3.875 分，两端均停止。本例仅验证推理，训练和性能不适用，未声明加速。固定版统计不变。

[Mini-InternVL 4B Phi-3](../support/evidence/phi3-eager-v2-279445.md) · CUDA v2 验收 eager 配置，仅复用失败作业中成功的原生阶段。`269091.0` → `279445.0` · [315743.0 / 315743.1](../support/evidence/phi3-buffers-315743.json)

<a id="ocr-aligner-review"></a>

[原始 OCR 数组复核](../support/evidence/ocr-archive.json)覆盖每端 GOT-OCR 的 74,150,400 个值和 OvisOCR2 的 79,049,728 个值，全部有限且逐字节相同。[模型加载对照](../support/evidence/ocr-load-315536.json)核对了 GOT-OCR 的 471 个参数和 2 个缓冲区（315536.0 / 315536.1），以及 OvisOCR2 的 473 个参数和 3 个缓冲区（315538.0 / 315538.1）。每对步骤在 cscg-qh04 的同一张 RTX 4090 上使用 Transformers 5.13.0。名称、类型、形状和转为 FP32 后的 SHA-256 摘要全部一致，数值均有限，Jittor 零回退。本次仅补修复配置的加载证据，固定配置验收数不变。

[流式 SFT 短前缀对照 316524.0](../support/evidence/stream-prefix-316524.json)在单张 RTX 4090 上复用 Jittor 第 16 步适配器。前 32 个词元均未触发停止条件，探针要求全部抽样权重以 BF16 存储的检查失败。独立复算 FP32 合并结果，Q/V 抽样 21,504 项均与文件一致，按 BF16 取整后也均与加载值一致。完整生成尚未通过。

[流式训练输入复核](../support/evidence/stream-training-inputs-314485.json)使用原生 Transformers 4.56.2、5.13.0 及 Jittor 配合 5.13.0 离线重建。三路前 128 条输入和标签均相同，全部来自 Alpaca。加载器预处理时读取了 1,000 张 COCO 图片，这 128 条样本中没有图片。首行与两份训练日志匹配。按重建首步的 989 个有效标签折算，原生日志对应 674 个预测正确，Jittor 对应 40 个。准确率在适配器合并前已出现差距。历史日志不足以逐条核实实际训练顺序，两次 Slurm 失败状态均保留。

[316775.0 与 316780.0](../support/evidence/stream-first-316780.json)分别复用两端第 16 步检查点。五项输入一致，词嵌入转 FP32 后相同。首个已记录的数值差异出现在视觉图块投影。Jittor 的三个旋转频率缓冲区均为零。原生词元 32 和 785 同为 20.25 分，Jittor 首位为 151644。本次只读对照在采样前结束，尚未确定分叉原因。

[离线图块投影复算](../support/evidence/stream-patch-order-316780.json)使用原权重，按通道、深度、高度、宽度顺序执行 FP32 融合乘加，全部 1,766,400 个输出的摘要与 Jittor 一致。换用 BF16 输入后，两种累加顺序都未复现原生摘要。生成差异仍待解决。

[Qwen2-VL 权重对照](../support/evidence/qwen2-vl-base-checks-20261230.json) · Full Aligner 的 730 个初始参数转为 FP32 后，摘要均与五个原始分片匹配。插入图像前，两端流式推理的 373 个提示 ID 对应的 1,336,832 个嵌入值均与原表一致。失败步骤 316524.0 留下的词嵌入与输出头共 6 行样本也与原权重一致，尚未核对完整合并模型。

[第 16 步的 LoRA 更新](../support/evidence/stream-adapter-comparison-20261230.json)在 196 个语言投影上均有差异。差值的 Frobenius 范数与原生更新范数之比为 1.490，该比值仅衡量适配器更新。两端适配器均未修改视觉投影。Jittor 合并文件中以 FP32 保存的 131 个视觉参数与 Full Aligner 精度差异涉及的参数逐项同名。Full Aligner 317239.0 修复后的三个旋转频率缓冲区摘要均与流式原生侧一致，对流式推理的影响仍待验证。

[流式推理旋转频率初始化](../support/evidence/stream-rotary-lifecycle-20261230.json) · 两端适配器选中了相同的 196 个投影。在两个旋转模块的独立对照中，PyTorch 在 meta 设备上创建张量，替换三个缓冲区后才初始化模块。Jittor 在 CPU 上创建张量，只在替换前初始化了模块。历史步骤 316780.0 的三个缓冲区摘要均匹配全零值。对生成结果的影响尚待验证。

[全量与 LoRA 对齐层训练日志](../support/evidence/align-first-sample.json)显示，两例首步词元准确率均为原生 50.68%、Jittor 4.063%。[全量对齐层首批只读对照](../support/evidence/align-first-batch.json)发现，进入模型前，原生首批索引为 34 和 26，Jittor 为 0 和 31。315641.0 和 315713.0 各在单张 RTX 4090 上执行一次前向，未更新参数。730 个参数转为 FP32 后的摘要全部一致，其中 131 个视觉参数的存储类型不同，另有 3 个旋转频率缓冲区数值不同。输入不同，两次损失不能直接比较。[全量对齐层独立采样对照](../support/evidence/align-order-316395.json)在种子 42 和 43 下均离线复现全部 19 批。316395.0 在单张 RTX 4090 上复现了 315641.0 的首批 10 个输入字段和词嵌入输出。首差在视觉投影输入，原生为 BF16，Jittor 为 FP32。首批损失分别为 0.571305 和 1.794521。两端均未更新参数。[316578.0](../support/evidence/align-cast-316578.json) 确认磁盘投影权重为 BF16，加载器赋值前后均为 FP32。BF16 投影已逐位一致。在内存中对齐 131 个视觉参数的精度后，首个视觉块的输出仍有差异，损失为 1.808219，未更新参数。[317239.0](../support/evidence/align-frequency-317239.json) 在全量对齐层首批前向前重新初始化三个全零旋转频率缓冲区，148 个 FP32 值均与原生一致。10 个输入字段相同，未更新参数。损失降至 0.575342，原生为 0.571305，首个视觉块输出仍不同。两项单卡对照均保留在 L1。

[视觉主干训练失败记录](../support/evidence/freeze-vit-325009.json) · Jittor 使用一个数据加载线程时，单卡 LoRA 324811.0 和双卡全量训练 325009.0 均未完成第一步。两次崩溃时主线程都在为梯度检查点保存随机数状态，另一线程正在准备位置索引。串行加载时，单卡 LoRA 324862.0 显存不足，双卡 LoRA 324976.0 在拼接旋转频率时尝试将 cuda:1 的值写入 cuda:0。全量训练前的 385 个可训练张量名称和元素数均与 PyTorch 一致。语言侧两个频率缓冲区的摘要均匹配 FP32 全零数组，视觉侧 20 个频率均不在 (0, 1] 内。现有调用栈无法确定崩溃原因。

[Full Aligner 标签计数](../support/evidence/align-label-counts-315641.json)使用训练模板离线重建了全部 38 条样本。两端最先发出的 4 个微批各含 8 条样本，仅 2 条重合。原生 315641.0 共 146 个有效标签，Jittor 315713.0 共 1,280 个。两端都只对首个微批执行前向，分别有 30 和 449 个有效标签，均与历史标签摘要一致。316395.0、316578.0 和 317239.0 已匹配原生的前 4 个微批顺序和首批标签。这些对照没有执行完整的参数更新步骤。

[Full 和 LoRA Aligner 指标复核](../support/evidence/align-window-314575.json) · 离线重建的末步中，原生没有图像，Jittor 有 4 张图。两次原生训练的末步梯度范数均为零。末次训练准确率覆盖第 2 至 5 步。用相同的 26 个重建验证标签和日志准确率反推，原生两例各答对 15 个词元，Jittor Full 和 LoRA 分别答对 3 和 4 个。这些计数来自历史日志推算。下文另列 LoRA 同批复核。

[LoRA 对齐层同批复核](../support/evidence/cuda-unit-326553.md) · 326472.0 和 326553.0 各用一张 RTX 4090。候选将 131 个冻结视觉参数恢复为 BF16 后，19 个训练微批和两个验证批输入一致，梯度与参数均在容差内，验证词元准确率均为 57.69%。327048.0 以两端各自的累积梯度回放 AdamW，逐次精确复现五步权重，两端的一阶矩和二阶矩差异均在容差内。

[Full Aligner 损失复核](../support/evidence/align-loss-grid-317239.json)使用首个微批的 30 个标签和累积组的 146 个标签。按 FP32 先求均值再缩放，只有一个 FP32 总和能复现原生 315641.0 的损失，缩放前约为 83.410469。仅将总和舍入到 BF16 得到 83.5，对应损失 0.571918。同一假设下，317239.0 的损失 0.575342 对应总和 84。仅靠最后一次舍入无法解释差异。该计算未确定实际调用的内核，验收等级不变。

[GOT-OCR HF CUDA v2](../support/evidence/f-astra3-got-ocr-l2-profile-20261220.md) · 记录的 Transformers 5.13.0 配置通过前 200 字符原断言及 L2。`279410.0` → `280049.0`

[GOT-OCR 输入对照](../support/evidence/got-ocr-inputs-275719.json) · 使用 Swift `ff512877` 和 Transformers 5.13.0 离线复核，两端均复现 289 个提示词元，3,145,728 个 FP32 像素值全部一致。4.56.2 慢速处理器复现了 275774.0 的 BF16 输入。275774.0 与 275834.0 有 9,388 个像素值不同，涉及的 1,808 个图块与首个视觉块输入发生变化的位置完全重合。275834.0 与 279410.0 的像素相同，投影输出有 476 项不同，其中 1 项超出容差。修复配置 280049.0 的投影输出与 279410.0 完全一致。未新增 CUDA 通过项。

[OvisOCR2 输入](../support/evidence/ovisocr2-template-inputs-20261230.json) · 在 Swift `ff512877` 下，两端均复现了 280243.0 和 280810.0 记录的 933 个提示词元。离线重建的 4,952,064 个 FP32 图像值全部一致。两端解码器从历史词元还原了断言中的 480 个字符，模板停止条件均在第 226 个词元首次命中。历史 CUDA 结果仍仅适用于修复配置。

[OvisOCR2 独立配置 L2](../support/evidence/f-astra3-ovisocr2-l2-profile-20261220.md) 按 CUDA v2 验收记录配置 · `280243.0` → `280810.0`。24 个语言层输出和 226 步 logits 全部逐位一致。

<a id="qwen-vl-replay"></a>

283298.0 在单张 RTX 4090 上从原生首块输出重放第 2 至 32 块和合并层。[Qwen2.5-VL-3B](../support/evidence/g-astra2-qwen2-5-vl-20261218.md) 和 [Qwen2-VL-2B](../support/evidence/g-astra2-qwen2-vl-20261218.md) 的最终视觉特征均逐位一致。Qwen2-VL 连续推理 283400.0 的回答和 76 步最高分 ID 与 282514.0 一致，全词表分数中 3,077,918 个超差。Qwen2.5-VL 连续推理 286090.0 的回答和 65 步最高分 ID 与 282539.0 一致，4,972,256 个分数超差。首层独立回放 283551.0 向 Triton 传入已核实的对齐属性后，Qwen2-VL 的 1 个 RMSNorm 差异和 8 个 QKV 差异均消失。连续推理探针 286500.0 和 286501.0 的视觉特征与预填充分数均匹配原生，解码时两项回复均分叉。固定 4 个 warp、检查对齐并特化归约步长后，两项通过固定请求 L2。Swift 和 pipeline 两路的 Qwen2.5-VL 共 19,751,680 个分数、Qwen2-VL 共 23,094,272 个分数均一致。同卡对照 286997.0 和 286945.0 的回复均一致，延迟比均高于 L4 的 3 倍上限。

<a id="deepseek-vl-response"></a>

[DeepSeek-VL](../support/evidence/g-astra2-deepseek-vl-20261218.md) 在同卡 278161.0 与 278162.0 的回答共 298 个字符，逐字相同。当时视觉特征有差异。修复后单独重放视觉分支，283191.0 的编码和投影与 278161.0 逐字节一致。原生 283262.0 与候选 283669.0 的 171 项 TurboMind 导入和 6,656,000 个分数全部一致。L2 仅覆盖单次图像请求。修复 FP16 LayerNorm 并关闭自动图重放后，286315.0 的 14 条回复均一致。纠正 CSV 表头解析错误后，[L4 复核](../support/evidence/g-astra2-deepseek-vl-l4-20261221.md)确认延迟与采样峰值显存比分别为 1.035 和 1.027。

<a id="gsm8k-paired"></a>

[训练评测 327085.0](../support/evidence/train-eval-327085.json) 完成 20 步且回退为零。四轮 GSM8K 每轮 10 题，候选答对 0、1、3、2 题，原生 260806.0 答对 1、2、3、4 题。质量差异待查。
[GSM8K 逐题核验](../support/evidence/a-operator-localization-20261212.md#gsm8k-paired) 对照 260806.0 和 260840.0 第 5、10、15、20 步的 40 对记录，抽取答案相同 13 对，全文相同 2 对。训练 L2 仍待核验。

<a id="gptq-attention-replay"></a>

[GPTQ 第 1 层](../support/evidence/a-gptq-block1-270496-20261216.md) 回放 270629.0 的 Q、K、V 相同，278994.0 与 279110.0 重建掩码后均复现各自归档，61,440 个 FP16 值中仍有一处差异。280476.0 的三种等价掩码及 280658.0 的 cuDNN 9.19 均保留该差异。281277.0 原生指定 cuDNN 后注意力输出与候选全部一致。281331.0 使用有序 FP16 RMSNorm 后第 1 号块对齐，末位仍有 3891 个分数超差。修复 SiLU 后，281380.0 的 36 个解码块输出及 151936 个末位分数全部一致，限定配置 CUDA L2 通过。

<a id="dpo-frozen"></a>

[DPO 适配器对照](../support/evidence/a-dpo-minimal-original-20261208.md#dpo-frozen) 复用 278360.0 超时前保存的原生数组，候选由 278390.0 补齐。分别固定两份适配器后，两个后端共 303,872 个末位值相同。278559.0 和 278562.0 对齐输入及可训练初值后，首步 168 个 LoRA B 梯度张量均有差异。278682.0 修复后，LoRA A 零梯度衰减的 1,966,080 个值全部匹配。278738.0 在两端关闭 BF16 低精度归约后，首层带偏置 Q、K、V 投影逐值相同。278832.0 两步回放的梯度相对误差为 4.69% 和 6.40%。281017.0 和 281031.0 复核注意力后端差异。原生 cuDNN 回放 281034.0 仍有 4.58% 和 6.24% 的梯度相对误差。显式 cuBLAS 回放 281202.0 把首步降至 1.41%，第二步仍为 6.23%。281290.0 调整原生带偏置投影的归约后，两步分别为 1.44% 和 6.06%。数学注意力回放 281571.0 / 281575.0 降至 1.35% 和 5.10%，仍有 687 和 22680 个梯度值超差。284336.0 首批对数概率完全一致，两步梯度超差数变为 255 和 52674。末层回放 284801.0 至 285058.0 将七组 LoRA B 权重梯度差异从 98 个降至零，286486.0 调整重复头梯度的归约顺序后，末层 16 处观测和注意力 12 份张量均与原生逐位一致。281571.0 与 286553.0 在数学注意力受控回放中的两步共 8,798,208 个梯度值全部一致。287260.0 分开计算 K/V 偏置并展开分组头后，固定前缀的 180 个位置分数全部一致。287294.0 改由框架处理分组头后仍逐值一致。[290651.0](../support/evidence/a-dpo-full-bias-20261223.md) 保留 K/V 线性层原调用后，180 个位置的分数仍全部相同。291440.0 复用候选梯度，两步参数更新和末步 672 份动量张量均与原生逐值一致。291509.0 载入与第二步更新一致的参数后，固定前缀的 180 个位置分数均与原生逐值一致。官方训练 L2 仍待验证。

[Llama 3.1](../support/evidence/a-llama3-20261218.md) 在 280643.0 的 40015872 个分数完全一致。280869.0 在固定概率下复现 312 个有效词元。280892.0 独立生成的采样词元与有效分数全部一致。完整验收限于两条固定日期提示。

<a id="qwen2-prefix-scores"></a>

[Qwen2-7B](../support/evidence/g-dataset-stream-20261217.md) 在 280540.0 重建十个分歧点，1520640 个分数全部一致。280596.0 和 280619.0 共用 RoPE 缓冲区，十条冻结缓存轨迹的 430189056 个分数均一致。280874.0 和 280890.0 共享旋转频率，十条提示独立生成的 2999 个词元全部一致。完整验收限于该配置，历史采样仍未核验。

<a id="glm41-image-329914"></a>

[GLM-4.1V 图片模板](../support/evidence/glm41-image-329914.md) · 图片适配配置通过 CUDA L1。314982.0 与 329914.0 各用单张 RTX 4090，两端各自的 Swift 与 Jinja 回复一致，均正确描述小猫和四只羊。保留 329760.0 的任务质量失败。

<a id="gemma3n-audio-scores"></a>

[Gemma 3n E4B 音频模板](../support/evidence/gemma3n-audio-324916.md) · 283176.0 和 324916.0 四次回复一致，原例按 CUDA L1 验收。独立分数 L2 未通过，每套模板 11,545,600 项中有 4,185,208 项超差。

[Gemma 3n E4B 音频](../support/evidence/a-gemma3n-20261218.md) 283176.0 与 284036.0 的 1,676 个参数和 186 个缓冲区全部一致。两端均通过模板一致性断言。跨框架比较时，两路均在第 8 个词元出现分歧。294471.0 独立回放 AltUp，第 0 层四支输入均与原生一致。CUDA L2 仍待验收。

<a id="keye-video-scores"></a>

[Keye 视频](../support/evidence/a-keye-vl-1-5-20261219.md) · 按 CUDA v2 验收 Transformers 4.52.4 下 `test_keye_vl_1_5` 原例的前 200 字符断言。PyTorch 280731.0 与 Jittor 280791.0 各用两张 RTX 4090。854 个参数、39 个缓冲区和四个生成输入一致，两端分数全部有限，候选零回退。原例未断言完整回复或分数。独立分数 L2 未通过，同输入的 9,116,160 个分数中有 2,469,520 个超差，第 60 个词元不同。训练、恢复和性能不适用。

<a id="merge-training"></a>

[LoRA 合并前训练](../support/evidence/b-lora-merge-unobserved-state-20261211.md) 对照 280799.0 与 280803.0。统一初值及两批输入后，梯度相对误差为 2.46% 和 5.15%，零值位置分别差 4 处和 6 处。 后续受控回放 285026.0 的首批损失与 336 份梯度逐位一致，[290211.0](../support/evidence/a-merge-optimizer-20261222.md) 使用归档梯度，两次参数更新和 672 份动量均一致。290243.0 连续两批训练的损失均相同，梯度、参数与动量均无超差，零值位置一致。291267.0 的 290 份合并权重均在容差内，生成回复与存档一致，291451.0 的 155 个生成词元及 23,550,080 个分数逐值一致。291729.0 从重建检查点恢复全部 672 份 AdamW 动量至 CUDA，尚未验证原候选检查点的恢复。

<a id="classification-adapters"></a>

[Qwen2.5](../support/evidence/a-cls-llm-prefetch-fixed-20261209.md) 的四对同步数检查点与 [InternVL2](../support/evidence/a-cls-mllm-prefetch-fixed-20261209.md) 的两对检查点中，每个适配器张量都有差异。共享初值后，280332.0 和 280428.0 的 InternVL2 首批梯度相对误差为 5.67% 和 2.28%。283872.0 的损失和评分头梯度与原生一致，LoRA B 梯度仍有 1,182 个值超差。284394.0 的冻结 QKV 局部重计算输出和输入梯度与原生逐位一致。284802.0 未复现修复前候选的梯度，相关断言失败。与原生对照时，4,400,896 个梯度值均满足容差，零值位置一致。[InternVL2 首批回放](../support/evidence/a-classification-replay-20261221.md) 286942.0 的损失、70 个中间张量及全部 4,400,896 个梯度值与原生一致，尚未更新参数。287166.0 四次累积梯度均逐值一致，首次更新后参数和两组矩估计均在容差内。287245.0 复用 287221.0 裁剪后的梯度，首次更新的参数及两组矩估计均逐值一致。283806.0 与 283870.0 的 Qwen2.5 分类首微批损失和梯度零值位置一致，9,235,456 个梯度值均满足容差。 291711.0 的 Qwen2.5 受控回放中，四次累积梯度、首次更新后的参数及两组 AdamW 矩估计均与原生逐值一致。294459.0 分层回放第 18、19 微批，67 组 LoRA B 累积梯度逐值一致。294597.0 恢复第 18 微批状态后，第 19、20 微批损失和每批 393 组累积梯度均逐值一致。292531.0 的 InternVL2 第 30 微批注意力独立回放中，23 处观测与原生一致。292553.0 第 30 至 32 微批的损失和累积梯度逐值一致。292668.0 从两组原生参数分段回放，第 33 至 40 微批也逐值一致。292726.0 另用原生归档梯度连续更新，第 9、10 步参数和两组动量均逐值一致。训练 L2 仍待验收。

<a id="embedding-inputs"></a>

[向量模型输入检查](../support/evidence/a-embedding-candidate-original-269015-20261216.md) 279388.0 的 392 个 LoRA 初值与 437 个微批逐批一致。279431.0 与 279577.0 在四次累积后梯度相对误差为 3.11%。284337.0 在第 0 层首次出现偏差。286320.0 的首微批 28 层输出均与原生一致。随后 286555.0 的独立归一化回放中，16,384 个输出和对应输入梯度均逐位一致。[287213.0](../support/evidence/a-embedding-attention-replay-20261221.md) 的 InfoNCE 损失与全部 8,192 个输入梯度值完全一致。287234.0 首次更新前的四次损失及每个微批累积的 392 份梯度均逐值一致。292388.0 在第 38 微批的归一化独立回放中匹配全部八个数组。292488.0 第 38 至 40 微批损失和累积梯度逐值一致。训练 L2 仍待验证。[ModernBERT](../support/evidence/a-modernbert-original-269473-20261216.md) 279426.0 匹配全部五处归档输入哈希和 138 个初值中的 137 个。279641.0 验证了截断边界修复，分类头哈希仍不同。279905.0 共享初值后 138 个梯度仍有差异。280024.0 验证 LayerNorm 修复后分类头输出相对误差从 86.45% 降至 0.24%。280053.0 的梯度相对误差降至 0.56%，零值位置仍差 6 处。280164.0 验证了 FP32 残差加法，分类头相对误差升至 0.35%。280253.0 的梯度相对误差为 0.52%，零值位置差 9 处。284347.0 分类头回放的 11 处结果逐位一致。292430.0 关闭梯度跟踪后，首层 MLP 前的 LayerNorm 独立回放中 82944 个值逐值一致。292504.0 与指定 cuDNN 的原生记录相比，编码器 224 处一致，分类头 6 处不同。292590.0 独立回放池化后，分类头输入的 1536 个值逐值一致。292802.0 用两份已保存的输入独立回放分类头，两路各六处观测均逐值一致。294303.0 使用原生输出梯度回放分类头，输入梯度和四组参数梯度均逐值一致。[286948.0](../support/evidence/a-classification-replay-20261221.md) 的嵌入归一化和首层 QKV 投影均与原生一致，首差位于注意力输出投影的输入。[287192.0](../support/evidence/a-embedding-attention-replay-20261221.md) 定位到 82,944 个注意力输出中的 5 个差异。训练 L2 仍待验收。

[ZeRO-3 验证 294286.0](../support/evidence/a-resume-only-model-20261218.md) 的首轮与重算在 168 处 dropout 的随机数区间一致，首批损失仍与原生不同。

<a id="regression-checkpoints"></a>

279294.0 和 279296.0 分别对齐[文本回归](../support/evidence/e-reg-llm-20261217.md)和[多模态回归](../support/evidence/e-reg-mllm-20261217.md)的 25 步训练。两项的 392 个 LoRA 张量均有差异。279320.0 和 279380.0 核对首批输入一致，LoRA A 与评分头的初值不同。279435.0 共享初值后两项梯度相对误差为 2.74% 和 1.29%。283821.0 和 283823.0 与 283776.0 的首批损失和梯度零值位置均一致。文本回归梯度无超差，多模态回归有 238 个值超差。调整 RMSNorm 后，285391.0 的多模态回归末两层梯度全部一致，全模型超差值增至 283 个。[受控验证](../support/evidence/a-regression-update-adjoint-20261222.md)中，290234.0 的文本回归归档梯度更新和 290224.0 的多模态反向七处观测均逐值一致。290348.0 的多模态首批梯度仅剩 9 个值不同，均在容差内，零值位置一致。291264.0 固定输入后，单独回放的 K 投影梯度完全一致。291482.0 使用有序归约后，归档输入下的 K 投影梯度和 LoRA B 梯度均与原生一致。292492.0 按参数类型恢复双矩后，两组回归的第 4 步 AdamW 独立更新均逐值一致。290749.0 连续训练至第 8 个微批时，梯度仍有 56 处零值位置不同。文本回归 291300.0 固定原生 QKV 输出梯度后，两个微批的 14 处观测均一致。291481.0 回放注意力反向传播时，两批 K 投影梯度合计有 3 个值不同。训练 L2 仍待验收。

<a id="reward-gkd-checkpoints"></a>

[奖励模型](../support/evidence/a-ppo-rm-20261218.md) 第 13 步和[多轮 GKD](../support/evidence/a-gkd-multi-turn-20261219.md) 第 99 步的归档适配器相对误差分别为 2.31% 和 7.11%。 两端合并同一份原生第 13 步适配器后，对同一条 253 词元输入的奖励分数均为 3.65625。受控溢出测试中，修复后的 AdamW 在两种模式下各 13 次跳步信号均与原生一致。292436.0 的奖励模型调度器在三个检查点均与原生一致，第 13 步仍有 56619 个适配器值超差。294453.0 回放奖励模型第 0 层 RMSNorm，输出及固定上游梯度下的输入梯度均逐值一致。训练 L2 仍待验收。

[六项 SFT 训练记录](../support/evidence/sft-training-metrics-20261230.json)覆盖 AWQ、BNB、HQQ、GPTQ、`test_llm_transformers_4_33` 和生成评估。每对使用相同模型版本和训练步数。34 对日志中的学习率全部一致，损失和梯度范数从首步起每次均有差异。每次各用一张 RTX 4090，仅 GPTQ 的两次记录来自同一张卡。原生侧四项使用检查点对照，另两项使用 pytest。生成评估候选 275414.0 的 pytest 通过，外层退出码为 124。打印样例相同不能证明批次顺序或初值相同。此处仅比较日志精度下的数值，验收等级不变。


[AWQ LoRA 权重增量](../support/evidence/awq-adapter-deltas-20261230.json) · 第 25 步，拼接 A、B 参数的相对误差为 2.80%，权重增量 `4 × BA` 的相对误差为 31.46%。五对检查点中，`gate_proj` 和 `up_proj` 合计占增量误差平方和约 78%。最早保存的检查点在第 5 步，无法据此定位训练首次分叉。

[BNB 批次形状](../support/evidence/bnb-padded-rows-20261230.json) · Jittor 步骤 275501.0 的 11 个训练与验证记录点中，两个投影宽度的填充行数首次出现顺序均与离线重建一致。每个宽度包含 88 种训练形状和 1 种验证形状。重复形状的顺序、样本身份及梯度仍待核实。

[Qwen-7B-Chat 输入复核](../support/evidence/qwen7-tokenizer-replay-20261230.json) · 使用原版 QWenTokenizer 和 Qwen2 分词器处理 198 条训练样本与 2 条验证样本，输入 ID 和标签摘要均一致。89 种填充行数首次出现的顺序与 Jittor 步骤 276986.0 相同。两端历史运行均使用 Transformers 4.56.2。日志无法确认每批样本的身份，两端首步损失仍有差异。

[SFT 监督词元复核](../support/evidence/sft-label-windows-20261230.json)使用 Qwen2 分词器离线重建分母，七项测试的 88 条训练准确率均与重建结果相容。五项带验证的 25 步对照每次验证有 205 个监督词元，25 对记录中有 12 对推算的命中数相同，验证损失则逐次不同。无法由此证明历史批次顺序或预测内容相同，验收等级不变。


[SFT 生成评估](../support/evidence/sft-prediction-evaluation-20261230.json)中，原生对照 279225.0 和候选 275414.0 均按 ROUGE-L 选中第 5 步，结束时均未重新加载最佳检查点。第 5、10、15 步的四条回复中，分别有 2、3、4 条相同。第 15 步四项评分一致，但适配器仍有 392 个张量不同。第 17 步四项评分再次出现差异，ROUGE-L 分别为 50.716973 和 51.608008。末步仅比对汇总分数，候选逐条回复和末步权重尚未核实。外层退出码仍为 124。


<a id="quantized-adapter-logits"></a>

[AWQ](../support/evidence/a-awq-20261218.md) 和 [GPTQ](../support/evidence/a-gptq-20261218.md) 在 278691.0 和 278692.0 复用第 25 步适配器，首选词元均与原生一致。末位输出最大绝对差分别为 0.06934 和 0.02734，均维持 L1。启用 FlashAttention 2 后，AWQ 283047.0（split_k_iters=1）与 GPTQ 283045.0 在固定提示下各有 152,064 个末位分数与原生逐位相同，训练仍待对齐。279236.0 对齐 AWQ 的 25 步训练，末步适配器相对误差为 2.80%。279227.0 和 279229.0 分别对齐 [BNB](../support/evidence/a-bnb-20261218.md) 与 [HQQ](../support/evidence/a-hqq-20261218.md) 的 25 步训练，末步适配器相对误差为 2.80% 和 3.27%。

<a id="arc-predictions"></a>

[ARC 评测](../support/evidence/a-arc-20261219.md) 在 278283.0 单张 RTX 4090 上完成。两个子集两端均得 6/10，20 题中 19 题提取答案相同。完整验收包含 280968.0 和 280971.0 的固定顺序 CUDA L2，分数与预测全部一致，Easy 为 6/10，Challenge 为 5/10。
[RealWorldQA 输入](../support/evidence/realworldqa-inputs-20261230.json) · 两端离线重建的十张图网格一致，82,536,384 个 FP32 像素值全部相同。省略第二次 JPEG 编码会改变九张图。两端服务各记录 84 个生成词元，回复重新分词后各有 74 个词元，无法还原原始生成 ID。


<a id="realworldqa-ten"></a>

[RealWorldQA 质量复测](../support/evidence/g-astra2-realworldqa-20261220.md) 在 280202.0 单张 RTX 4090 上完成。候选端在评分前收到 10 份响应，答对 7 题，与原生总分一致。旧作业 254758.0 的 0 分记录保留，原生 284026.0 与候选 280202.0 的十题预测和判分逐项相同，数值 CUDA L2 仍待验证。

[官方 pytest 324847.0](../support/evidence/realworldqa-pytest-324847.json) 沿用上述 Swift 适配配置，回环请求超时为 1200 秒，在单张 RTX 4090 上通过。评分前收到全部十条回复，预测和判分与原生 284026.0 逐题相同，答对七题。父进程和服务关闭时的回退计数均为零。关闭后出现信号量清理警告。原生 pytest 250619.0 同样答对七题。按后端加载依赖并由 Qwen 生成位置编码的配置通过原例十题验收。训练和性能不适用，未授予张量 L2。

[ChatGLM4 首层](../support/evidence/g-astra2-chatglm4-qkv-293490.json) · 293074.0 调整归约顺序，293095.0 使用 CUDA rsqrtf，配合融合偏置后首层 741,888 个 QKV 值逐位一致。293453.0 与 293490.0 分段回放的注意力和首层输出逐位一致。完整 L2 仍未通过。

<a id="omni-text-component"></a>

[分段复现](../support/evidence/b-astra2-omni-text-20261220.md) · Qwen2.5-Omni 分段复现的 9 个文本预测和 25 个图文预测均与原生逐值相同。独立 CUDA 核函数已复现默认初始化的 12 个滤波系数、64 个逆频率值和 12 个组合求和结果。292863.0 使用外部初始化函数写入 Jittor CUDA 张量，滤波器、逆频率、混合和与 FP32 和 BF16 全表均逐位一致。292886.0 分块读取输出层与词嵌入权重，两份摘要均与存档一致。[官方 L2](../support/evidence/b-omni-vision-313090.md) 已在 313090.0 通过，68 个预测向量全部相同。

<a id="sft-paired-logits"></a>

[SFT 恢复和模板](../support/evidence/a-sft-originals-20261208.md) 在 278277.0 的同一张 RTX 4090 上通过两项共享权重推理对照，每项 151,936 个末位值全部相同。292458.0 恢复原生 CUDA 随机偏移后，续训首个微批的 144 处前向结果全部一致。279026.0 的模板前四个微批次 CUDA 随机计数均与原生一致，梯度相对误差从 24.06% 降至 2.95%，零值位置仍有 980 处差异。281320.0 与 281322.0 的归约对照中，误差降至 1.18%，零值位置相差 905 处。283220.0 回放冻结输出层的序列切片，前向结果与输入梯度均和原生逐位一致。283316.0 首个微批次的第 23 层 up_proj 与 q_proj 共六份 LoRA B 张量均逐位一致。训练 L2 仍待核验。

<a id="sft-state-readback"></a>

278321.0 在独立进程重载 [epoch](../support/evidence/a-epoch-20261218.md) 和 [eval_strategy](../support/evidence/a-eval-strategy-20261218.md) 适配器，生成长度或措辞有变化。279186.0 和 279188.0 采用 Transformers 4.56.2 后分别与候选同为 39 和 25 步，末步适配器相对误差为 3.56% 和 2.98%。278353.0 和 278355.0 分别读回 [predict_with_generate](../support/evidence/a-predict-with-generate-20261218.md) 的三份和 [Liger](../support/evidence/a-liger-sft-20261218.md) 的一份 AdamW 状态。各用单张 RTX 4090，未验证完整续训。Liger 回放 291564.0 共享适配器并固定前缀后，39 个位置的分数均与原生一致。292841.0 共享固定概率矩阵，39 次抽样及 40 个随机数状态均一致。[Liger 自由生成](../support/evidence/cuda-unit-320155.md) 320043.0 的 40 个词元和前 39 行分数一致，320155.0 修复后用相同前缀核对末行，逐值一致。279225.0 对照第 5、10、15 步，12 条生成回复有 9 条完全一致，其中第 15 步全部一致。

<a id="guard-logits"></a>

[Qwen3Guard](../support/evidence/a-qwen3guard-splitkv-20261219.md) 的单卡修复配置在 278107.0 通过 L2。原提示末位的 151,936 个值与 241899.0 逐位一致。沿用既有 L1 和限定 L4，固定版计数不变。

[YuFeng-XGuard](../support/evidence/a-yufeng-same-card-20261220.md) 在 280946.0 通过原同卡 L2 比较。末位 151,936 个值与 241928.0 逐位一致。修复配置单列，固定版计数不变。

<a id="ovisocr2-vision"></a>

[OvisOCR2](../support/evidence/f-astra3-ovisocr2-profile-20261220.md) 在 280211.0 通过全文断言，29 个视觉检查点全等，首步 logits 仍超差。沿用已有 L1 计数。

<a id="got-ocr-supplement"></a>

[GOT-OCR HF](../support/evidence/f-astra3-got-ocr-profile-20261218.md) 在 275774.0 和 275834.0 通过原始前 200 字符断言。279410.0 与 279411.0 也通过该断言。128 步最高分词元均相同，279411.0 的视觉第 2 层超差。279738.0 的 12 个视觉层均逐值一致，仍有 126 步 logits 超差。沿用已有 L1 计数。

### 固定版本测试记录

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU / host | 100 个选定官方节点 | 部分验证 | [原始执行摘要](#execution-results) | 其他官方节点 |
| NVIDIA / CUDA | 290 个选定 L1 节点 | 部分验证 | [原始执行摘要](#execution-results) | 其他官方节点及当前默认固定版本 |
| AMD / ROCm | — | 未验证 | — | 尚无选定节点 |
| Ascend | — | 未验证 | — | 尚无选定节点 |

| 测试场景 | 选定节点数 | 设备记录 |
|---|---:|---|
| `tests/general/test_data_preprocess.py`<br>[Jittor data-preprocess7-candidate-v1-official · 7/0/0](#execution-data-preprocess7-candidate-v1-official), [PyTorch data-preprocess7-native-v1-junit · 7/0/0](#execution-data-preprocess7-native-v1-junit), [Jittor messages-host4-candidate-v1-official · 4/0/0](#execution-messages-host4-candidate-v1-official), [PyTorch messages-host4-native-v1-junit · 4/0/0](#execution-messages-host4-native-v1-junit), [Jittor provider-messages-host3-candidate-v1-official · 3/0/0](#execution-provider-messages-host3-candidate-v1-official), [PyTorch provider-messages-host3-native-v1-junit · 3/0/0](#execution-provider-messages-host3-native-v1-junit) | 14 | CPU / host |
| `tests/general/test_data_preprocess.py`<br>待补 | 1 | NVIDIA / CUDA |
| `tests/infer/test_infer_engine_limits.py`<br>[Jittor cpu-logic-candidate · 6/0/0](#execution-cpu-logic-candidate), [PyTorch cpu-logic-oracle · 6/0/0](#execution-cpu-logic-oracle) | 3 | CPU / host |
| `tests/infer/test_transformers_engine.py`<br>[Jittor transformers-engine-candidate · 0/0/0 · 收集错误](#execution-transformers-engine-candidate), [Jittor transformers-engine-candidate-v2 · 0/0/0 · 收集错误](#execution-transformers-engine-candidate-v2), [Jittor transformers-engine-candidate-v3 · 0/0/0 · 收集错误](#execution-transformers-engine-candidate-v3), [Jittor transformers-engine-candidate-v5 · 3/0/0](#execution-transformers-engine-candidate-v5), [PyTorch transformers-engine-oracle · 3/0/0](#execution-transformers-engine-oracle), [PyTorch transformers-engine-oracle-placement-v2 · 3/0/0](#execution-transformers-engine-oracle-placement-v2) | 3 | NVIDIA / CUDA |
| `tests/llm/test_template.py`<br>`tests/llm/test_custom.py`<br>[PyTorch gptq-native-original · 1/0/0](#execution-gptq-native-original), [Jittor gptq-jittor-original · 1/0/0](#execution-gptq-jittor-original), [Jittor a-nemotron-supported-profile-original-262933 · 1/0/0](#execution-a-nemotron-supported-profile-original-262933) | 2 | NVIDIA / CUDA |
| `tests/test_align/test_template/test_llm.py`<br>[PyTorch a-math15b-original-torch-20261209 · 1/0/0](#execution-a-math15b-original-torch-20261209), [Jittor a-math15b-original-jittor-20261209 · 1/0/0](#execution-a-math15b-original-jittor-20261209), [PyTorch a-qwen3-4b-original-torch-20261210 · 1/0/0](#execution-a-qwen3-4b-original-torch-20261210), [Jittor a-qwen3-4b-original-jittor-20261210 · 1/0/0](#execution-a-qwen3-4b-original-jittor-20261210), [Jittor e-ernie-jittor-original-262373 · 1/0/0](#execution-e-ernie-jittor-original-262373), [PyTorch astra2-codegeex4-native-312408 · 1/0/0](#execution-astra2-codegeex4-native-312408), [Jittor astra2-codegeex4-candidate-312409 · 1/0/0](#execution-astra2-codegeex4-candidate-312409), [PyTorch astra2-gpt-oss-native-313435 · 1/0/0](#execution-astra2-gpt-oss-native-313435) | 3 | NVIDIA / CUDA |
| `tests/megatron/test_ray_gkd.py`<br>[Jittor ray-gkd-candidate-cpu4 · 4/0/0](#execution-ray-gkd-candidate-cpu4), [Jittor ray-gkd-candidate-scheduler-cpu3 · 3/0/0](#execution-ray-gkd-candidate-scheduler-cpu3), [PyTorch ray-gkd-oracle-assemble-cpu · 1/0/0](#execution-ray-gkd-oracle-assemble-cpu), [PyTorch ray-gkd-oracle-cpu5 · 4/1/0](#execution-ray-gkd-oracle-cpu5), [PyTorch ray-gkd-oracle-scheduler-cpu4 · 3/1/0](#execution-ray-gkd-oracle-scheduler-cpu4) | 7 | CPU / host |
| `tests/megatron/test_ray_gkd.py`<br>[Jittor ray-gkd-candidate-build-cuda · 1/0/0](#execution-ray-gkd-candidate-build-cuda), [Jittor ray-gkd-candidate-cuda4 · 0/0/0](#execution-ray-gkd-candidate-cuda4), [Jittor ray-gkd-candidate-cuda4-l2 · 4/0/0](#execution-ray-gkd-candidate-cuda4-l2), [Jittor ray-gkd-candidate-cuda4-v2 · 4/0/0](#execution-ray-gkd-candidate-cuda4-v2), [PyTorch ray-gkd-oracle-build-cuda · 1/0/0](#execution-ray-gkd-oracle-build-cuda), [PyTorch ray-gkd-oracle-cuda4 · 4/0/0](#execution-ray-gkd-oracle-cuda4), [PyTorch ray-gkd-oracle-cuda4-l2 · 4/0/0](#execution-ray-gkd-oracle-cuda4-l2) | 5 | NVIDIA / CUDA |
| `tests/test_align/test_rlhf_loss.py`<br>[Jittor rlhf-loss-candidate · 4/0/0](#execution-rlhf-loss-candidate), [Jittor rlhf-loss-candidate-l2 · 4/0/0](#execution-rlhf-loss-candidate-l2), [PyTorch rlhf-loss-oracle · 4/0/0](#execution-rlhf-loss-oracle), [PyTorch rlhf-loss-oracle-l2 · 4/0/0](#execution-rlhf-loss-oracle-l2), [PyTorch rlhf-loss-oracle-placement · 3/0/0](#execution-rlhf-loss-oracle-placement) | 5 | NVIDIA / CUDA |
| `tests/train/test_pt.py`<br>`tests/train/test_rlsd_reweight.py`<br>`tests/train/test_sdar_loss.py`<br>`tests/train/test_sft.py`<br>`tests/train/test_vllm_importance_sampling_basic.py`<br>[Jittor full-sft-minimal-candidate-v1-official · 1/0/0](#execution-full-sft-minimal-candidate-v1-official), [PyTorch full-sft-minimal-native-v1-junit · 1/0/0](#execution-full-sft-minimal-native-v1-junit), [Jittor importance-candidate · 16/0/0](#execution-importance-candidate), [PyTorch importance-oracle · 16/0/0](#execution-importance-oracle), [Jittor lora-sft-minimal-candidate-v1-official · 1/0/0](#execution-lora-sft-minimal-candidate-v1-official), [PyTorch lora-sft-minimal-native-v1-junit · 1/0/0](#execution-lora-sft-minimal-native-v1-junit), [Jittor pretrain-minimal-candidate-v1-official · 0/1/0](#execution-pretrain-minimal-candidate-v1-official), [Jittor pretrain-minimal-candidate-v2-official · 1/0/0](#execution-pretrain-minimal-candidate-v2-official), [Jittor pretrain-minimal-candidate-v3-official · 1/0/0](#execution-pretrain-minimal-candidate-v3-official), [PyTorch pretrain-minimal-native-junit · 0/1/0](#execution-pretrain-minimal-native-junit), [PyTorch pretrain-minimal-native-v2-junit · 0/1/0](#execution-pretrain-minimal-native-v2-junit), [PyTorch pretrain-minimal-native-v3-junit · 1/0/0](#execution-pretrain-minimal-native-v3-junit), [Jittor rlsd-candidate · 7/0/0](#execution-rlsd-candidate), [Jittor rlsd-candidate-l2 · 7/0/0](#execution-rlsd-candidate-l2), [PyTorch rlsd-oracle · 7/0/0](#execution-rlsd-oracle), [PyTorch rlsd-oracle-l2 · 7/0/0](#execution-rlsd-oracle-l2), [Jittor sdar-candidate · 9/0/0](#execution-sdar-candidate), [Jittor sdar-candidate-l2 · 8/1/0](#execution-sdar-candidate-l2), [Jittor sdar-candidate-l2-v2 · 9/0/0](#execution-sdar-candidate-l2-v2), [PyTorch sdar-oracle · 9/0/0](#execution-sdar-oracle), [PyTorch sdar-oracle-l2 · 9/0/0](#execution-sdar-oracle-l2), [PyTorch sdar-oracle-l2-v2 · 9/0/0](#execution-sdar-oracle-l2-v2), [Jittor a-sdar-two-returns-jittor-cuda-20261210 · 2/0/0](#execution-a-sdar-two-returns-jittor-cuda-20261210), [PyTorch a-sdar-three-returns-torch-cuda-20261210 · 3/0/0](#execution-a-sdar-three-returns-torch-cuda-20261210), [Jittor a-sdar-three-returns-jittor-cuda-20261210 · 3/0/0](#execution-a-sdar-three-returns-jittor-cuda-20261210), [PyTorch a-sdar-beta-modes-returns-torch-cuda-20261210 · 3/0/0](#execution-a-sdar-beta-modes-returns-torch-cuda-20261210), [Jittor a-sdar-beta-modes-returns-jittor-cuda-20261210 · 3/0/0](#execution-a-sdar-beta-modes-returns-jittor-cuda-20261210), [Jittor c-pt-original-matched-l2-258905 · 1/0/0](#execution-c-pt-original-matched-l2-258905), [Jittor c-sft-original-matched-l2-258905 · 1/0/0](#execution-c-sft-original-matched-l2-258905), [PyTorch astra3-pt-mllm-native-20261223 · 1/0/0](#execution-astra3-pt-mllm-native-20261223), [PyTorch astra3-streaming16-reused-train-20261223 · 1/0/0](#execution-astra3-streaming16-reused-train-20261223), [PyTorch astra2-moe-native-312933 · 1/0/0](#execution-astra2-moe-native-312933), [PyTorch astra2-streaming-native-ce128-313664 · 1/0/0](#execution-astra2-streaming-native-ce128-313664) | 34 | NVIDIA / CUDA |
| `tests/utils/test_assemble_teacher_topk_logprobs.py`<br>`tests/utils/test_max_reserved_memory.py`<br>`tests/utils/test_torch_utils.py`<br>[Jittor cpu-logic-candidate · 6/0/0](#execution-cpu-logic-candidate), [PyTorch cpu-logic-oracle · 6/0/0](#execution-cpu-logic-oracle), [Jittor ray-gkd-candidate-topk-cpu4 · 4/0/0](#execution-ray-gkd-candidate-topk-cpu4), [PyTorch ray-gkd-oracle-topk-cpu4 · 4/0/0](#execution-ray-gkd-oracle-topk-cpu4), [Jittor c-find-sub-module-no-build-failure · 0/0/0](#execution-c-find-sub-module-no-build-failure), [PyTorch c-find-sub-module-native-cpu · 1/0/0](#execution-c-find-sub-module-native-cpu), [Jittor c-find-sub-module-jittor-cpu · 1/0/0](#execution-c-find-sub-module-jittor-cpu) | 8 | CPU / host |
| `tests/utils/test_multi_teacher.py`<br>`tests/utils/test_teacher_advantage.py`<br>`tests/utils/test_assemble_teacher_topk_logprobs.py`<br>[Jittor multi-teacher-candidate · 3/0/0](#execution-multi-teacher-candidate), [Jittor multi-teacher-candidate-l2 · 3/0/0](#execution-multi-teacher-candidate-l2), [PyTorch multi-teacher-oracle · 3/0/0](#execution-multi-teacher-oracle), [PyTorch multi-teacher-oracle-l2 · 3/0/0](#execution-multi-teacher-oracle-l2), [Jittor teacher-advantage-candidate · 2/0/0](#execution-teacher-advantage-candidate), [PyTorch teacher-advantage-oracle · 2/0/0](#execution-teacher-advantage-oracle), [PyTorch teacher-advantage-oracle-l2 · 2/0/0](#execution-teacher-advantage-oracle-l2), [PyTorch c-topk4-torch-cuda-20261208 · 4/0/0](#execution-c-topk4-torch-cuda-20261208), [Jittor c-topk4-jittor-cuda-20261208 · 4/0/0](#execution-c-topk4-jittor-cuda-20261208), [PyTorch c-streaming4-native-nccl2-261025 · 4/0/0](#execution-c-streaming4-native-nccl2-261025), [Jittor c-streaming4-candidate-nccl2-262370 · 4/0/0](#execution-c-streaming4-candidate-nccl2-262370) | 14 | NVIDIA / CUDA |
| `tests/tuners/test_swift_base.py`<br>[PyTorch c-swift-forward4-shared-init-torch-cuda-20261208 · 4/0/0](#execution-c-swift-forward4-shared-init-torch-cuda-20261208), [Jittor c-swift-forward4-shared-init-jittor-cuda-20261208 · 4/0/0](#execution-c-swift-forward4-shared-init-jittor-cuda-20261208) | 20 | NVIDIA / CUDA |
| `tests/test_align/test_cls.py`<br>[PyTorch b-cls-align-native-original-20261211 · 1/0/0](#execution-b-cls-align-native-original-20261211), [Jittor b-cls-align-jittor-original-20261211 · 1/0/0](#execution-b-cls-align-jittor-original-20261211) | 1 | NVIDIA / CUDA |
| `tests/utils/test_async_rewards.py`<br>`tests/utils/test_file_utils.py`<br>`tests/utils/test_hub_utils.py`<br>`tests/utils/test_io_utils.py`<br>[Jittor C host11 · 11/0/0](#unit-execution-c-host11) | 11 | CPU / host |
| `tests/utils/test_rewards.py`<br>[Jittor C rewards24 · 24/0/0](#unit-execution-c-rewards24) | 24 | CPU / host |
| `tests/utils/test_multi_teacher.py`<br>[Jittor C teacher24 · 20+4/0/0](#unit-execution-c-teacher24) | 24 | CPU / host |
| `tests/utils/test_split_str_parts_by.py`<br>[Jittor C split1 · 1/0/0](#unit-execution-c-split1) | 1 | CPU / host |
| `tests/tuners/test_peft.py`<br>`tests/tuners/test_swift_base.py`<br>[Jittor C tuner host5 · 5/0/0](#unit-execution-c-tuner-host5) | 5 | CPU / host |
| `tests/tuners/test_extra_state_dict.py`<br>`tests/tuners/test_swift_base.py`<br>[Jittor C tuner host3 · 3/0/0](#unit-execution-c-tuner-host3-20261205) | 3 | CPU / host |

[12 月 6 日复核与新增 CUDA 节点](../support/evidence/unit-review-20261206.md)

<a id="host-test_dataset_info"></a>

[`tests/general/test_dataset.py::test_dataset_info`](../support/evidence/host-unit-303483.md) · 303483.0 · 两端均通过原例，计入主机功能验收。未验证逐行等价，不计入 CUDA。

<a id="host-test_deepseek_v4_flash_thinking"></a>

[`tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_thinking`](../support/evidence/host-template-batch-1225.md) · host-b41a06ac46d7 · 主机 L1 通过，独立原生对照待补。

<a id="host-test_deepseek_v4_flash_reasoning_effort"></a>

[`tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_reasoning_effort`](../support/evidence/host-template-batch-1225.md) · host-b41a06ac46d7 · 主机 L1 通过，独立原生对照待补。

<a id="host-test_deepseek_v4_flash_generation_prompt"></a>

[`tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_generation_prompt`](../support/evidence/host-template-batch-1225.md) · host-b41a06ac46d7 · 主机 L1 通过，独立原生对照待补。

<a id="host-test_deepseek_v4_flash_chat_mode"></a>

[`tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_chat_mode`](../support/evidence/host-template-batch-1225.md) · host-b41a06ac46d7 · 主机 L1 通过，独立原生对照待补。

<a id="host-test_deepseek_v4_flash_tool_call"></a>

[`tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_tool_call`](../support/evidence/host-template-batch-1225.md) · host-b41a06ac46d7 · 主机 L1 通过，独立原生对照待补。

<a id="host-test_deepseek_v4_flash_tool_call_keeps_history_thinking"></a>

[`tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_tool_call_keeps_history_thinking`](../support/evidence/host-template-batch-1225.md) · host-b41a06ac46d7 · 主机 L1 通过，独立原生对照待补。

<a id="host-test_deepseek_v4_flash_parallel_tool_calls"></a>

[`tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_parallel_tool_calls`](../support/evidence/host-template-batch-1225.md) · host-b41a06ac46d7 · 主机 L1 通过，独立原生对照待补。

<a id="host-test_deepseek_v4_flash_is_text_only"></a>

[`tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_is_text_only`](../support/evidence/host-template-batch-1225.md) · host-b41a06ac46d7 · 主机 L1 通过，独立原生对照待补。

<a id="host-test_deepseek_v2_5"></a>

[`tests/test_align/test_template/test_template.py::test_deepseek_v2_5`](../support/evidence/host-template-batch-1225.md) · host-ac1391a6e63a · 主机 L1 通过，独立原生对照待补。

<a id="host-test_qwen2_5_math_reward"></a>

[`tests/test_align/test_template/test_template.py::test_qwen2_5_math_reward`](../support/evidence/host-template-batch-1225.md) · host-ac1391a6e63a · 主机 L1 通过，独立原生对照待补。

<a id="host-test_deepseek_v3_1"></a>

[`tests/test_align/test_template/test_template.py::test_deepseek_v3_1`](../support/evidence/host-template-batch-1225.md) · host-ac1391a6e63a · 主机 L1 通过，独立原生对照待补。

<a id="host-test_preserve_thinking"></a>

[`tests/test_align/test_template/test_template.py::test_preserve_thinking`](../support/evidence/host-template-batch-1225.md) · host-3f8df5296984 · 主机 L1 通过，独立原生对照待补。

<a id="host-test_modelscope_hub"></a>

[`tests/general/test_model.py::test_modelscope_hub`](../support/evidence/host-batch-c36d2322f149.md) · host-c36d2322f149 · 两端均成功加载处理器，计入主机功能验收。不计入 CUDA。

<a id="host-test_mllm"></a>

[`tests/general/test_template.py::test_mllm`](../support/evidence/host-batch-18ff22f1152a.md) · host-18ff22f1152a · 主机 L1 通过，独立原生对照待补。

<a id="host-test_kto"></a>

[`tests/general/test_dataset.py::test_kto`](../support/evidence/host-batch-2660795de229.md) · host-2660795de229 · 主机 L1 通过，独立原生对照待补。

<a id="host-test_cls"></a>

[`tests/general/test_dataset.py::test_cls`](../support/evidence/host-batch-2660795de229.md) · host-2660795de229 · 主机 L1 通过，独立原生对照待补。

<a id="host-test_template"></a>

[`tests/general/test_template.py::test_template`](../support/evidence/host-batch-ec72f231844e.md) · host-ec72f231844e · 主机 L1 通过，独立原生对照待补。

<a id="host-test_llm_dataset_map"></a>

[`tests/general/test_template.py::test_llm_dataset_map`](../support/evidence/host-batch-df65e72080f1.md) · host-df65e72080f1 · 主机 L1 通过，独立原生对照待补。

- `tests/test_align/test_template/test_video.py::test_ovis2_5` · [复核证据](../support/evidence/seven-group-unit-sync-20261209.md#dec11-update)
- `tests/test_align/test_template/test_vision.py::test_mineru2_5_pro` · [复核证据](../support/evidence/seven-group-unit-sync-20261209.md#dec11-update)
- `tests/eval/test_eval.py::test_eval_mllm` · [复核证据](../support/evidence/seven-group-unit-sync-20261209.md#dec11-update)
- `tests/test_align/test_template/test_video.py::test_qwen2_vl` · [复核证据](../support/evidence/seven-group-unit-sync-20261209.md#dec10-efg)
- `tests/test_align/test_template/test_vision.py::test_florence` · [复核证据](../support/evidence/seven-group-unit-sync-20261209.md)
- `tests/eval/test_eval.py::test_eval_native` · [复核证据](../support/evidence/seven-group-unit-sync-20261209.md)
- `tests/test_align/test_template/test_agent.py::test_qwen_zh` · [复核证据](../support/evidence/seven-group-unit-sync-20261209.md)
- `tests/test_align/test_template/test_agent.py::test_qwen_zh_parallel` · [复核证据](../support/evidence/seven-group-unit-sync-20261209.md)
- `tests/test_align/test_template/test_agent.py::test_react_en` · [复核证据](../support/evidence/seven-group-unit-sync-20261209.md)
- `tests/test_align/test_template/test_agent.py::test_react_zh` · [复核证据](../support/evidence/seven-group-unit-sync-20261209.md)
- `tests/test_align/test_template/test_agent.py::test_toolbench` · [复核证据](../support/evidence/seven-group-unit-sync-20261209.md)
- `tests/eval/test_eval.py::test_eval_llm` · [复核证据](../docs/validation-b-eval-llm-original-cuda-20261208.md)
- `tests/test_align/test_template/test_vision.py::test_internvl2` · [复核证据](../docs/validation-b-internvl2-original-cuda-20261208.md)
- `tests/test_align/test_template/test_tool.py::test_qwen2_5` · [复核证据](../docs/validation-b-qwen25-tool-original-cuda-20261208.md)
- `tests/test_align/test_template/test_vision.py::test_deepseek_vl` · [复核证据](../support/evidence/f-vision-cuda-20261209.md)
- `tests/test_align/test_template/test_vision.py::test_llava_onevision_hf` · [复核证据](../support/evidence/f-vision-cuda-20261209.md)
- `tests/export/test_quant.py::test_bert` · [复核证据](../docs/validation-d-export-bert-gptq-original-20261205.md)
- `tests/export/test_quant.py::test_fp8` · [复核证据](../docs/validation-d-export-fp8-native-20261205.md)
- `tests/export/test_quant.py::test_reward_model` · [复核证据](../support/evidence/d-reward-original32768-frozen500-20261212.md)
- `tests/train/test_cls.py::test_llm` · [复核证据](../support/evidence/a-cls-llm-prefetch-fixed-20261209.md)
- `tests/train/test_sft.py::test_resume_from_checkpoint` · [复核证据](../support/evidence/a-sft-originals-20261208.md)
- `tests/train/test_sft.py::test_template` · [复核证据](../support/evidence/a-sft-originals-20261208.md)
- `tests/train/test_rlhf.py::test_dpo_minimal` · [复核证据](../support/evidence/a-dpo-minimal-original-20261208.md)
- `tests/infer/test_main.py::test_cli` · [复核证据](../support/evidence/d-infer-cli-stream-cuda-20261208.md)
- `tests/infer/test_mllm.py::test_stream` · [复核证据](../support/evidence/d-infer-cli-stream-cuda-20261208.md)
- `tests/tuners/test_swift_base.py::TestSwift::test_swift_lora_injection` · [复核证据](../support/evidence/c-swift-state-cuda-20261208.md)
- `tests/infer/test_mllm.py::test_infer` · [复核证据](../support/evidence/d-infer-cli-stream-cuda-20261208.md)
- `tests/infer/test_main.py::test_cli_jinja` · [复核证据](../support/evidence/d-infer-cli-stream-cuda-20261208.md)
- `tests/tuners/test_swift_restuning.py::TestSwiftResTuning::test_swift_restuning_vit` · [复核证据](../support/evidence/c-extra-state-vit-cuda-20261208.md)
- `tests/tuners/test_swift_base.py::TestSwift::test_swift_lora_injection_bf16` · [复核证据](../support/evidence/c-switching-l2-bf16-cuda-20261208.md)
- `tests/infer/test_infer.py::test_stream` · [复核证据](../support/evidence/d-original-gpu-six-20261209.md)
- `tests/infer/test_logprobs.py::test_infer` · [复核证据](../support/evidence/d-logprobs-original-cuda-20261209.md)
- `tests/infer/test_logprobs.py::test_stream` · [复核证据](../support/evidence/d-logprobs-original-cuda-20261209.md)
- `tests/infer/test_infer.py::test_infer` · [复核证据](../support/evidence/d-plain-full100-original-cuda-20261209.md)
- `tests/train/test_cls.py::test_mllm` · [复核证据](../support/evidence/a-cls-mllm-prefetch-fixed-20261209.md)
- `tests/infer/test_sglang.py::test_engine_stream` · [复核证据](../support/evidence/d-sglang-stream-original-cuda-20261209.md)
- `tests/infer/test_sglang.py::test_infer` · [复核证据](../support/evidence/d-sglang-pair-original-cuda-20261209.md)
- `tests/infer/test_sglang.py::test_engine` · [复核证据](../support/evidence/d-sglang-pair-original-cuda-20261209.md)
- `tests/export/test_quant.py::test_vlm_bnb_quant` · [复核证据](../support/evidence/d-vlm-nf4-original-cuda-20261209.md)
- `tests/infer/test_max_memory.py::test_max_memory` · [复核证据](../support/evidence/d-maxmemory-original-cuda-20261209.md)
- `tests/infer/test_sglang.py::test_eval` · [复核证据](../support/evidence/d-sglang-arc-original-cuda-20261209.md)
- `tests/export/test_quant.py::test_audio_quant` · [复核证据](../support/evidence/d-awq-original-cuda-20261210.md)
- `tests/export/test_quant.py::test_llm_quant` · [复核证据](../support/evidence/d-awq-original-cuda-20261210.md)
- `tests/export/test_quant.py::test_vlm_quant` · [复核证据](../support/evidence/d-vlm-awq-original-cuda-20261210.md)
- `tests/test_align/test_template/test_vision.py::test_internvl2_phi3` · [复核证据](../docs/validation-b-mini4b-phi3-l1-20261210.md)
- `tests/test_align/test_template/test_vision.py::test_internvl2_5_mpo` · [复核证据](../support/evidence/b-internvl25-mpo-original-l1-20261210.md)
- `tests/test_align/test_template/test_vision.py::test_qwen2_5_omni` · [复核证据](../support/evidence/b-omni-vision-original-l1-20261212.md)
- `tests/test_align/test_template/test_vision.py::test_internvl3_5_hf` · [复核证据](../support/evidence/b-hf-original-consistency-l1-20261212.md)
- `tests/train/test_train_eval.py::test_train_eval_loop` · [复核证据](../support/evidence/a-operator-localization-20261212.md)
- `tests/test_align/test_template/test_vision.py::test_got_ocr_hf` · [复核证据](../support/evidence/d-got-ocr-hf-original-cuda-20261213.md)
- `tests/test_align/test_template/test_vision.py::test_paddle_ocr` · [复核证据](../support/evidence/f-paddle-ocr-original-cuda-20261213.md)
- `tests/test_align/test_template/test_vision.py::test_glm_edge_v` · [复核证据](../support/evidence/f-glm-edge-v-original-cuda-20261213.md)
- `tests/test_align/test_template/test_vision.py::test_got_ocr` · [复核证据](../support/evidence/f-got-ocr2p0-original-cuda-20261213.md)
- `tests/test_align/test_template/test_video.py::test_internvl2_5` · [复核证据](../support/evidence/f-internvl2p5-video-original-cuda-20261213.md)
- `tests/test_align/test_template/test_video.py::test_qwen3_vl` · [复核证据](../support/evidence/f-qwen3vl-video-original-cuda-20261213.md)
- `tests/test_align/test_template/test_audio.py::test_qwen3_asr` · [复核证据](../support/evidence/f-qwen3asr-audio-original-cuda-20261213.md)
- `tests/test_align/test_template/test_vision.py::test_ovis_ocr2` · [复核证据](../support/evidence/d-ovisocr2-original-cuda-20261213.md)
- `tests/test_align/test_template/test_vision.py::test_internvl3_hf` · [复核证据](../support/evidence/b-internvl3-hf-original-l1-20261213.md)
- `tests/deploy/test_logprobs.py::test_pt` · [复核证据](../docs/validation-b-qwen2-7b-logprobs-original-l1-20261214.md)
- `tests/test_align/test_template/test_vision.py::test_ovis2_5` · [复核证据](../support/evidence/f-ovis2p5-vision-original-cuda-20261216.md)
- `tests/eval/test_eval.py::test_eval_url` · [复核证据](../support/evidence/g-eval-url-ovis2-original-cuda-20261216.md#eval-url)
- `tests/test_align/test_vllm_vlm.py::test_ovis2` · [复核证据](../support/evidence/g-eval-url-ovis2-original-cuda-20261216.md#ovis2)
- `tests/infer/test_main.py::test_dataset` · [复核证据](../support/evidence/g-dataset-stream-20261217.md)
- `tests/test_align/test_template/test_agent.py::test_hunyuan` · [复核证据](../support/evidence/g-agent-l1-20261217.md)
- `tests/test_align/test_template/test_agent.py::test_llama3` · [复核证据](../support/evidence/g-agent-l1-20261217.md)
- `tests/test_align/test_template/test_agent.py::test_qwen_en` · [复核证据](../support/evidence/g-agent-l1-20261217.md)
- `tests/test_align/test_template/test_agent.py::test_qwen_en_parallel` · [复核证据](../support/evidence/g-agent-l1-20261217.md)
- `tests/test_align/test_template/test_agent.py::test_hermes` · [复核证据](../support/evidence/g-agent-l1-20261217.md)
- `tests/test_align/test_template/test_agent.py::test_chatglm4` · [复核证据](../support/evidence/g-agent-l1-20261217.md)
- `tests/test_align/test_template/test_agent.py::test_glm4` · [复核证据](../support/evidence/g-agent-l1-20261217.md)
- `tests/test_align/test_template/test_llm.py::test_qwen3_guard` · [复核证据](../support/evidence/a-guard-reviewed-20261217.md)
- `tests/test_align/test_template/test_llm.py::test_yufeng_xguard` · [复核证据](../support/evidence/a-guard-reviewed-20261217.md)
- `tests/test_align/test_template/test_llm.py::test_hunyuan` · [复核证据](../support/evidence/e-hunyuan4b-20261217.md)
- `tests/app/test_app.py::test_llm` · [复核证据](../support/evidence/g-app-llm-20261217.md)
- `tests/test_align/test_template/test_llm.py::test_megrez` · [复核证据](../support/evidence/e-megrez-l1-20261217.md)
- `tests/test_align/test_template/test_llm.py::test_yi_coder` · [复核证据](../support/evidence/e-astra3-yi-coder-20261217.md)
- `tests/test_align/test_template/test_llm.py::test_glm_edge` · [复核证据](../support/evidence/e-astra3-glm-edge-20261217.md)
- `tests/test_align/test_template/test_llm.py::test_minicpm5` · [复核证据](../support/evidence/e-astra3-minicpm5-20261217.md)
- `tests/test_align/test_template/test_llm.py::test_phi4_mini` · [复核证据](../support/evidence/e-astra3-phi4-mini-20261217.md)
- `tests/test_align/test_template/test_llm.py::test_deepseek_prover_v2` · [复核证据](../support/evidence/e-prover-v2-l1-20261217.md)
- `tests/test_align/test_template/test_agent.py::test_youtu` · [复核证据](../support/evidence/g-youtu-20261217.md)
- `tests/app/test_app.py::test_mllm` · [复核证据](../support/evidence/g-app-mllm-20261217.md)
- `tests/app/test_app.py::test_audio` · [复核证据](../support/evidence/g-app-audio-20261217.md)
- `tests/test_align/test_template/test_llm.py::test_yi` · [复核证据](../support/evidence/e-astra2-yi6b-20261217.md)
- `tests/test_align/test_template/test_llm.py::test_youtu_llm` · [复核证据](../support/evidence/e-astra3-youtu-20261217.md)
- `tests/train/test_multilabel.py::test_reg_mllm` · [复核证据](../support/evidence/e-reg-mllm-20261217.md)
- `tests/test_align/test_template/test_llm.py::test_internlm2` · [复核证据](../support/evidence/e-astra3-internlm2-20261217.md)
- `tests/test_align/test_template/test_llm.py::test_olmoe` · [复核证据](../support/evidence/e-astra2-olmoe-20261217.md)
- `tests/train/test_multilabel.py::test_reg_llm` · [复核证据](../support/evidence/e-reg-llm-20261217.md)
- `tests/deploy/test_logprobs.py::test_lmdeploy` · [复核证据](../support/evidence/a-lmdeploy-20261218.md)
- `tests/train/test_sft.py::test_llm_hqq` · [复核证据](../support/evidence/a-hqq-20261218.md)
- `tests/train/test_sft.py::test_predict_with_generate` · [复核证据](../support/evidence/a-predict-with-generate-20261218.md)
- `tests/train/test_sft.py::test_llm_bnb` · [复核证据](../support/evidence/a-bnb-20261218.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_deepseek_vl` · [复核证据](../support/evidence/g-astra2-deepseek-vl-20261218.md)
- `tests/train/test_sft.py::test_llm_awq` · [复核证据](../support/evidence/a-awq-20261218.md)
- `tests/train/test_sft.py::test_eval_strategy` · [复核证据](../support/evidence/a-eval-strategy-20261218.md)
- `tests/train/test_sample.py::test_sampling` · [复核证据](../support/evidence/a-sampling-20261218.md)
- `tests/train/test_sft.py::test_epoch` · [复核证据](../support/evidence/a-epoch-20261218.md)
- `tests/train/test_sft.py::test_llm_gptq` · [复核证据](../support/evidence/a-gptq-20261218.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_qwen2_vl` · [复核证据](../support/evidence/g-astra2-qwen2-vl-20261218.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_internvl2` · [复核证据](../support/evidence/g-astra2-internvl2-20261218.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_qwen2_5_vl` · [复核证据](../support/evidence/g-astra2-qwen2-5-vl-20261218.md)
- `tests/test_align/test_template/test_audio.py::test_gemma3n` · [复核证据](../support/evidence/a-gemma3n-20261218.md)
- `tests/test_align/test_template/test_video.py::test_minicpmv` · [复核证据](../support/evidence/a-minicpmv-20261218.md)
- `tests/test_align/test_template/test_video.py::test_mplug3` · [复核证据](../support/evidence/a-mplug3-20261218.md)
- `tests/train/test_sft.py::test_resume_only_model` · [复核证据](../support/evidence/a-resume-only-model-20261218.md)
- `tests/train/test_liger.py::test_sft` · [复核证据](../support/evidence/a-liger-sft-20261218.md)
- `tests/models/test_llm.py::test_llama3` · [复核证据](../support/evidence/a-llama3-20261218.md)
- `tests/train/test_ppo.py::test_rm` · [复核证据](../support/evidence/a-ppo-rm-20261218.md)
- `tests/train/test_sft.py::test_llm_transformers_4_33` · [复核证据](../support/evidence/a-llm-transformers-4-33-20261218.md)
- `tests/test_align/test_template/test_video.py::test_valley` · [复核证据](../support/evidence/a-valley-20261218.md)
- `tests/train/test_gkd.py::test_multi_turn` · [复核证据](../support/evidence/a-gkd-multi-turn-20261219.md)
- `tests/test_align/test_template/test_audio.py::test_midashenglm` · [复核证据](../support/evidence/a-midashenglm-20261219.md)
- `tests/test_align/test_template/test_video.py::test_keye_vl_1_5` · [复核证据](../support/evidence/a-keye-vl-1-5-20261219.md)
- `tests/train/test_embedding.py::test_reranker` · [复核证据](../support/evidence/a-reranker-20261219.md)
- `tests/test_align/test_template/test_video.py::test_qwen2_5_vl` · [复核证据](../support/evidence/a-qwen2-5-vl-20261219.md)
- `tests/test_align/test_template/test_vision.py::test_minicpmo` · [复核证据](../support/evidence/f-astra2-minicpmo-image-20261219.md)
- `tests/test_align/test_template/test_vision.py::test_minicpmv4_6` · [复核证据](../support/evidence/f-astra2-minicpmv46-image-20261219.md)
- `tests/test_align/test_template/test_vision.py::test_minicpmv4_5` · [复核证据](../support/evidence/f-astra2-minicpmv45-image-20261219.md)
- `tests/test_align/test_template/test_video.py::test_minicpmv4_5` · [复核证据](../support/evidence/a-minicpmv4-5-20261219.md)
- `tests/test_align/test_template/test_video.py::test_keye_vl` · [复核证据](../support/evidence/a-keye-vl-20261219.md)
- `tests/train/test_embedding.py::test_reranker2` · [复核证据](../support/evidence/a-reranker2-20261219.md)
- `tests/test_align/test_template/test_video.py::test_interns1` · [复核证据](../support/evidence/a-interns1-20261219.md)
- `tests/test_align/test_template/test_audio.py::test_qwen2_audio` · [复核证据](../support/evidence/a-qwen2-audio-20261219.md)
- `tests/test_align/test_template/test_video.py::test_qwen2_5_omni` · [复核证据](../support/evidence/a-qwen2-5-omni-20261219.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_internvl2_5` · [复核证据](../support/evidence/g-astra2-internvl25-4b-20261219.md)
- `tests/test_align/test_template/test_vision.py::test_internvl3_9b` · [复核证据](../support/evidence/b-astra2-internvl3-9b-20261219.md)
- `tests/test_align/test_template/test_llm.py::test_qwen2_5` · [复核证据](../support/evidence/a-astra2-qwen25-7b-1m-20261219.md)
- `tests/test_align/test_template/test_vision.py::test_mistral_2512` · [复核证据](../support/evidence/b-astra2-ministral-instruct-20261220.md)
- `tests/test_align/test_template/test_vision.py::test_mistral_2512_thinking` · [复核证据](../support/evidence/b-astra2-ministral-reasoning-20261220.md)
- `tests/test_align/test_template/test_llm.py::test_skywork_o1` · [复核证据](../support/evidence/a-astra2-skywork-o1-20261221.md)
- `tests/test_align/test_vllm_vlm.py::test_deepseek_ocr` · [复核证据](../support/evidence/cuda-unit-300951.md)
<a id="paddle-316020"></a>

- `tests/test_align/test_vllm_vlm.py::test_paddleocr_vl` · [复核证据](../support/evidence/cuda-unit-301155.md) · 原生功能对照，文本有差异 `306565.0` · 对照 316013.0 / 316020.0 在第 18 个词元分歧，候选前缀检查失败。316285.0 / 316278.0 的视觉首差在位置插值。316452.0 嵌入已对齐，首个 LayerNorm 仍有差异。317167.0 归一化和 QKV 已对齐，首差移至注意力输出。 · [328022.0 / 327989.0](../support/evidence/paddle-matched-328022.json) 在 vLLM 0.29.0 下全部 27 个词元一致，最大分数差 0.21875。两端均未通过旧版 30 词元检查。 · [328155.0](../support/evidence/paddle-official-328155.json) 通过上限 64 的官方请求，30 个词元和停止位置与 306565.0 一致。两端均未描述猫，仅验收 L1。
- `tests/test_align/test_vllm_vlm.py::test_deepseek_vl_v2` · [复核证据](../support/evidence/cuda-unit-304709.md)
- `tests/app/test_app.py::test_lora` · [复核证据](../support/evidence/cuda-unit-306572.md)
- `tests/deploy/test_logprobs.py::test_vllm_origin` · [复核证据](../support/evidence/cuda-unit-306856.md)
- `tests/deploy/test_logprobs.py::test_vllm` · [复核证据](../support/evidence/cuda-unit-306867.md)
- `tests/deploy/test_dataset.py::test_vllm` · [复核证据](../support/evidence/cuda-unit-306982.md)
- `tests/test_align/test_template/test_llm.py::test_llama` · [复核证据](../support/evidence/cuda-unit-311527.md)
- `tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl_video` · [复核证据](../support/evidence/cuda-unit-312953.md)
- `tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl` · [复核证据](../support/evidence/cuda-unit-313798.md) · CUDA v2 按限定配置验收图片全文。306934.0 和 313798.0 均匹配 318 字符。316639.0 预填充的 72 个语言层返回值摘要一致。316714.0 预填充分数和 15 个词元一致，首次解码的分数不同。独立配置 317529.0 的第 0 层 15 个测点一致。
- `tests/test_align/test_template/test_vision.py::test_qwen_vl` · [复核证据](../support/evidence/cuda-unit-313979.md)
- `tests/train/test_freeze.py::test_full_aligner` · [复核证据](../support/evidence/cuda-unit-314548.md)
- `tests/train/test_freeze.py::test_lora_aligner` · [复核证据](../support/evidence/cuda-unit-314575.md)
- `tests/test_align/test_template/test_audio.py::test_step_audio2_mini` · [复核证据](../support/evidence/cuda-unit-315202.md)
- `tests/test_align/test_template/test_audio.py::test_qwen_audio` · [复核证据](../support/evidence/cuda-unit-318643.md)
- `tests/deploy/test_dataset.py::test_lmdeploy` · [复核证据](../support/evidence/cuda-unit-318900.md)
- `tests/test_align/test_template/test_audio.py::test_xcomposer2d5_ol` · [复核证据](../support/evidence/cuda-unit-318883.md)
- `tests/test_align/test_template/test_tool.py::test_deepseek_r1_distill` · [复核证据](../support/evidence/a-r1-tool-profile-313336.md)
- `tests/test_align/test_template/test_llm.py::test_gemma3` · [复核证据](../support/evidence/f-astra3-gemma3-llm-profile-20261219.md)
- `tests/test_align/test_template/test_llm.py::test_gpt_oss` · [复核证据](../support/evidence/a-gpt-oss-profile-313733.md)
- `tests/test_align/test_template/test_llm.py::test_mimo` · [复核证据](../support/evidence/e-astra2-mimo-profile-20261218.md)
- `tests/test_align/test_template/test_llm.py::test_chatglm4` · [复核证据](../support/evidence/e-astra2-chatglm4-profile-20261218.md)
- `tests/test_align/test_template/test_vision.py::test_hunyuan_ocr` · [复核证据](../support/evidence/f-astra3-hunyuanocr-profile-20261218.md)
- `tests/test_align/test_template/test_vision.py::test_ui_tars` · [复核证据](../support/evidence/f-astra3-ui-tars-profile-20261218.md)
- `tests/test_align/test_template/test_vision.py::test_deepseek_ocr` · [复核证据](../support/evidence/f-astra3-deepseek-ocr-profile-20261219.md)
- `tests/test_align/test_template/test_vision.py::test_llama_vision` · [复核证据](../support/evidence/cuda-unit-327488.md)
- `tests/test_align/test_template/test_vision.py::test_step3_vl` · [复核证据](../support/evidence/cuda-unit-328676.md)
- `tests/test_align/test_template/test_vision.py::test_mplug_owl2` · [复核证据](../support/evidence/cuda-unit-329732.md)
- `tests/test_align/test_template/test_vision.py::test_ovis1_6` · [复核证据](../support/evidence/cuda-unit-327207.md)
- `tests/test_align/test_template/test_vision.py::test_ovis2` · [复核证据](../support/evidence/f-astra3-ovis2-ordered-rms-profile-20261219.md)
- `tests/test_align/test_template/test_vision.py::test_dots_ocr` · [复核证据](../support/evidence/f-astra3-dots-ocr-profile-20261218.md)
- `tests/test_align/test_template/test_vision.py::test_megrez_omni` · [复核证据](../support/evidence/f-astra3-megrez-omni-profile-20261218.md)
- `tests/test_align/test_template/test_vision.py::test_unlimited_ocr` · [复核证据](../support/evidence/f-astra3-unlimited-ocr-profile-20261219.md)
- `tests/test_align/test_template/test_vision.py::test_deepseek_janus` · [复核证据](../support/evidence/f-astra3-janus-pro-cu13-profile-20261219.md)
- `tests/test_align/test_template/test_vision.py::test_deepseek_ocr_2` · [复核证据](../support/evidence/f-astra3-deepseek-ocr-2-profile-20261218.md)
- `tests/test_align/test_template/test_vision.py::test_gemma3_vision` · [复核证据](../support/evidence/f-astra3-gemma3-vision-profile-20261218.md)
- `tests/test_align/test_template/test_vision.py::test_gemma4` · [复核证据](../support/evidence/f-astra3-gemma4-vision-profile-20261218.md)
- `tests/test_align/test_template/test_vision.py::test_interns1` · [复核证据](../support/evidence/f-astra3-intern-s1-mini-profile-20261218.md)
- `tests/test_align/test_template/test_vision.py::test_llava` · [复核证据](../support/evidence/f-astra3-llava-next-profile-20261218.md)
- `tests/test_align/test_template/test_vision.py::test_llava_hf` · [复核证据](../support/evidence/f-astra3-llava-hf-profile-20261218.md)
- `tests/test_align/test_template/test_vision.py::test_llava_onevision1_5` · [复核证据](../support/evidence/f-astra3-llava-onevision-15-profile-20261218.md)
- `tests/test_align/test_template/test_vision.py::test_medgemma3_vision` · [复核证据](../support/evidence/f-astra3-medgemma3-vision-profile-20261219.md)
- `tests/test_align/test_template/test_vision.py::test_minicpmv` · [复核证据](../support/evidence/f-astra3-minicpm-v-4-profile-20261218.md)
- `tests/test_align/test_template/test_vision.py::test_ovis1_6_llama3` · [复核证据](../support/evidence/f-astra3-ovis16-siglip-profile-20261219.md)
- `tests/test_align/test_template/test_vision.py::test_paligemma` · [复核证据](../support/evidence/f-astra3-paligemma-profile-20261218.md)
- `tests/test_align/test_template/test_vision.py::test_phi3_vision` · [复核证据](../support/evidence/f-astra3-phi35-vision-profile-20261218.md)
- `tests/test_align/test_template/test_vision.py::test_phi4_vision` · [复核证据](../support/evidence/f-astra3-phi4-vision-profile-20261219.md)
- `tests/test_align/test_template/test_vision.py::test_sailvl2` · [复核证据](../support/evidence/f-astra3-sailvl2-cudnn19-profile-20261219.md)
- `tests/test_align/test_template/test_vision.py::test_sensenova_si` · [复核证据](../support/evidence/f-astra3-sensenova-si-profile-20261218.md)
- `tests/test_align/test_template/test_vision.py::test_glm_ocr` · [复核证据](../support/evidence/f-astra3-glm-ocr-profile-20261220.md)
- `tests/test_align/test_template/test_vision.py::test_paligemma2` · [复核证据](../support/evidence/f-astra3-paligemma2-profile-20261220.md)
- `tests/test_align/test_template/test_vision.py::test_paddle_ocr_1_5` · [复核证据](../support/evidence/f-astra3-paddleocr-vl15-profile-20261220.md)
- `tests/test_align/test_template/test_vision.py::test_gemma3n` · [复核证据](../support/evidence/f-astra3-gemma3n-profile-20261220.md)
- `tests/test_align/test_template/test_vision.py::test_doc_owl2` · [复核证据](../support/evidence/f-astra3-docowl2-attention-profile-20261219.md)
- `tests/test_align/test_template/test_vision.py::test_keye_vl` · [复核证据](../support/evidence/f-astra3-keye-vl-profile-20261219.md)
- `tests/test_align/test_template/test_vision.py::test_keye_vl_1_5` · [复核证据](../support/evidence/f-astra3-keye-vl-15-image-profile-20261219.md)
- `tests/test_align/test_template/test_vision.py::test_mplug_owl3` · [复核证据](../support/evidence/f-astra3-mplug-owl3-profile-20261219.md)
- `tests/test_align/test_template/test_vision.py::test_glyph` · [复核证据](../support/evidence/f-astra3-glyph-profile-20261219.md)
- `tests/test_align/test_template/test_vision.py::test_qwen2_5_vl_batch_infer` · [复核证据](../support/evidence/f-astra3-qwen25-vl-batch-profile-20261219.md)
- `tests/test_align/test_template/test_vision.py::test_internvl3_8b` · [复核证据](../support/evidence/b-astra2-internvl3-8b-profile-20261218.md)
- `tests/test_align/test_template/test_vision.py::test_qwen3_vl` · [复核证据](../support/evidence/f-astra3-qwen3-vl-profile-20261218.md)
- `tests/test_align/test_template/test_llm.py::test_telechat2` · [复核证据](../support/evidence/e-astra2-telechat2-profile-20261219.md)
- `tests/test_align/test_template/test_llm.py::test_internlm` · [复核证据](../support/evidence/e-astra2-internlm-chat7b-profile-20261217.md)
- `tests/test_align/test_template/test_llm.py::test_internlm3` · [复核证据](../support/evidence/e-astra2-internlm3-profile-20261217.md)
- `tests/test_align/test_template/test_llm.py::test_minicpm` · [复核证据](../support/evidence/e-astra3-minicpm4-profile-20261217.md)
- `tests/deploy/test_dataset.py::test_vllm_origin` · [复核证据](../support/evidence/cuda-unit-324807.md)
- `tests/test_align/test_padding_side.py::test_mllm` · [复核证据](../support/evidence/cuda-unit-325251.md)
- `tests/deploy/test_dataset.py::test_pt` · [复核证据](../support/evidence/cuda-unit-325739.md)
- `tests/test_align/test_template/test_llm.py::test_deepseek_r1_distill` · [复核证据](../support/evidence/e-astra3-deepseek-r1-profile-20261217.md)
- `tests/test_align/test_padding_side.py::test_llm` · [复核证据](../support/evidence/cuda-unit-330128.md)
- `tests/deploy/test_logprobs.py::test_vllm_vlm` · [复核证据](../support/evidence/cuda-unit-314030.md)
- `tests/test_align/test_template/test_vision.py::test_deepseek_vl` · CUDA L2 · [双侧复核证据](../support/evidence/f-janus-deepseek-vl-original-cuda-20261213.md)
- `tests/test_align/test_template/test_vision.py::test_florence` · CUDA L2 · [双侧复核证据](../support/evidence/f-florence-original-cuda-20261213.md)
- `tests/test_align/test_template/test_vision.py::test_llava_onevision_hf` · CUDA L2 · [双侧复核证据](../support/evidence/f-llava-onevision-hf-original-cuda-20261213.md)
- `tests/test_align/test_template/test_vision.py::test_paddle_ocr` · CUDA L2 · [双侧复核证据](../support/evidence/f-paddle-ocr-original-cuda-20261213.md)
- `tests/test_align/test_template/test_vision.py::test_glm_edge_v` · CUDA L2 · [双侧复核证据](../support/evidence/f-glm-edge-v-original-cuda-20261213.md)
- `tests/test_align/test_template/test_vision.py::test_got_ocr` · CUDA L2 · [双侧复核证据](../support/evidence/f-got-ocr2p0-original-cuda-20261213.md)
- `tests/test_align/test_template/test_vision.py::test_mineru2_5_pro` · CUDA L2 · [双侧复核证据](../support/evidence/f-mineru2p5pro-original-cuda-20261213.md)
- `tests/test_align/test_template/test_video.py::test_ovis2_5` · CUDA L2 · [双侧复核证据](../support/evidence/f-ovis2p5-video-original-cuda-20261213.md)
- `tests/test_align/test_template/test_video.py::test_internvl2_5` · CUDA L2 · [双侧复核证据](../support/evidence/f-internvl2p5-video-original-cuda-20261213.md)
- `tests/test_align/test_template/test_video.py::test_qwen3_vl` · CUDA L2 · [双侧复核证据](../support/evidence/f-qwen3vl-video-original-cuda-20261213.md)
- `tests/test_align/test_template/test_audio.py::test_qwen3_asr` · CUDA L2 · [双侧复核证据](../support/evidence/f-qwen3asr-audio-original-cuda-20261213.md)
- `tests/infer/test_transformers_engine.py::test_batch_infer` · CUDA L2 · [双侧复核证据](../support/evidence/b-qwen-original-l2-20261213.md)
- `tests/infer/test_transformers_engine.py::test_single_infer_with_system` · CUDA L2 · [双侧复核证据](../support/evidence/b-qwen-original-l2-20261213.md)
- `tests/infer/test_transformers_engine.py::test_stream_infer` · CUDA L2 · [双侧复核证据](../support/evidence/b-qwen-original-l2-20261213.md)
- `tests/test_align/test_template/test_vision.py::test_internvl3_hf` · CUDA L2 · [双侧复核证据](../support/evidence/b-internvl3-hf-original-l2-20261214.md)
- `tests/test_align/test_template/test_vision.py::test_internvl3_5_hf` · CUDA L2 · [双侧复核证据](../support/evidence/b-internvl35-hf-original-l2-20261215.md)
- `tests/test_align/test_template/test_vision.py::test_ovis2_5` · CUDA L2 · [双侧复核证据](../support/evidence/f-ovis2p5-vision-original-cuda-20261216.md)
- `tests/deploy/test_logprobs.py::test_pt` · CUDA L2 · [双侧复核证据](../support/evidence/b-qwen2-7b-pt-l2-20261218.md)
- `tests/test_align/test_template/test_video.py::test_mplug3` · CUDA L2 · [双侧复核证据](../support/evidence/a-mplug3-20261218.md)
- `tests/test_align/test_template/test_video.py::test_valley` · CUDA L2 · [双侧复核证据](../support/evidence/a-valley-20261218.md)
- `tests/test_align/test_template/test_audio.py::test_midashenglm` · CUDA L2 · [双侧复核证据](../support/evidence/a-midashenglm-20261219.md)
- `tests/test_align/test_template/test_audio.py::test_qwen2_audio` · CUDA L2 · [双侧复核证据](../support/evidence/a-qwen2-audio-20261219.md)
- `tests/test_align/test_template/test_video.py::test_qwen2_5_omni` · CUDA L2 · [双侧复核证据](../support/evidence/a-qwen2-5-omni-20261219.md)
- `tests/test_align/test_template/test_llm.py::test_qwen2_5` · CUDA L2 · [双侧复核证据](../support/evidence/qwen2-5-state-309572.md)
- `tests/infer/test_main.py::test_dataset` · CUDA L2 · [双侧复核证据](../support/evidence/g-dataset-stream-20261217.md)
- `tests/models/test_llm.py::test_llama3` · CUDA L2 · [双侧复核证据](../support/evidence/a-llama3-20261218.md)
- `tests/test_align/test_template/test_vision.py::test_internvl3_9b` · CUDA L2 · [双侧复核证据](../support/evidence/internvl3-9b-state-315688.md)
- `tests/eval/test_eval.py::test_eval_native` · CUDA L2 · [双侧复核证据](../support/evidence/a-arc-20261219.md)
- `tests/train/test_sample.py::test_sampling` · CUDA L2 · [双侧复核证据](../support/evidence/a-sampling-20261218.md)
- `tests/test_align/test_template/test_vision.py::test_minicpmo` · CUDA L2 · [双侧复核证据](../support/evidence/minicpmo-state-310598.md)
- `tests/test_align/test_template/test_vision.py::test_minicpmv4_5` · CUDA L2 · [双侧复核证据](../support/evidence/minicpmv4-5-state-310526.md)
- `tests/llm/test_template.py::TestTemplate::test_template` · CUDA L2 · [双侧复核证据](../support/evidence/a-gptq-block1-270496-20261216.md)
- `tests/test_align/test_template/test_video.py::test_minicpmv4_5` · CUDA L2 · [双侧复核证据](../support/evidence/a-minicpmv4-5-20261219.md)
- `tests/test_align/test_template/test_video.py::test_minicpmv` · CUDA L2 · [双侧复核证据](../support/evidence/a-minicpmv-20261218.md)
- `tests/deploy/test_logprobs.py::test_lmdeploy` · CUDA L2 · [双侧复核证据](../support/evidence/a-lmdeploy-20261218.md)
- `tests/test_align/test_template/test_video.py::test_qwen2_5_vl` · CUDA L2 · [双侧复核证据](../support/evidence/a-qwen2-5-vl-20261219.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_deepseek_vl` · CUDA L2 · [双侧复核证据](../support/evidence/lmdeploy-deepseek_vl-pipeline-307332.md)
- `tests/test_align/test_template/test_llm.py::test_skywork_o1` · CUDA L2 · [双侧复核证据](../support/evidence/skywork-o1-state-309636.md)
- `tests/test_align/test_template/test_agent.py::test_llama3` · CUDA L2 · [双侧复核证据](../support/evidence/llama3-agent-state-307668.md)
- `tests/test_align/test_template/test_video.py::test_keye_vl` · CUDA L2 · [双侧复核证据](../support/evidence/a-keye-vl-20261219.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_qwen2_vl` · CUDA L2 · [双侧复核证据](../support/evidence/g-astra2-qwen2-vl-20261218.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_qwen2_5_vl` · CUDA L2 · [双侧复核证据](../support/evidence/g-astra2-qwen2-5-vl-20261218.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_internvl2` · CUDA L2 · [双侧复核证据](../support/evidence/lmdeploy-internvl2-pipeline-307045.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_internvl2_5` · CUDA L2 · [双侧复核证据](../support/evidence/lmdeploy-internvl2_5-pipeline-307325.md)
- `tests/test_align/test_template/test_vision.py::test_minicpmv4_6` · CUDA L2 · [双侧复核证据](../support/evidence/minicpmv4-6-state-310099.md)
- `tests/train/test_sft.py::test_full_sft_minimal` · CUDA L2 · [双侧复核证据](../support/evidence/a-full-sft-state-20261217.md)
- `tests/export/test_quant.py::test_lora_merge_export_minimal` · CUDA L2 · [双侧复核证据](../support/evidence/b-merge-training-logits-20261223.md)
- `tests/test_align/test_template/test_vision.py::test_mistral_2512_thinking` · CUDA L2 · [双侧复核证据](../support/evidence/mistral-2512-thinking-state-311093.md)
- `tests/test_align/test_template/test_vision.py::test_mistral_2512` · CUDA L2 · [双侧复核证据](../support/evidence/mistral-2512-state-310537.md)
- `tests/train/test_sft.py::test_resume_from_checkpoint` · CUDA L2 · [双侧复核证据](../support/evidence/cuda-unit-306843.md)
- `tests/test_align/test_template/test_llm.py::test_qwen3_guard` · CUDA L2 · [双侧复核证据](../support/evidence/qwen3guard-complete-l2-307370.md)
- `tests/test_align/test_template/test_llm.py::test_yufeng_xguard` · CUDA L2 · [双侧复核证据](../support/evidence/yufeng-complete-l2-307423.md)
- `tests/test_align/test_template/test_vision.py::test_qwen2_5_omni` · CUDA L2 · [双侧复核证据](../support/evidence/b-omni-vision-313090.md)
- `tests/train/test_embedding.py::test_embedding` · CUDA L2 · [双侧复核证据](../support/evidence/cuda-unit-314576.md)
- `tests/test_align/test_template/test_audio.py::test_step_audio2_mini` · CUDA L2 · [双侧复核证据](../support/evidence/cuda-unit-315202.md)
- `tests/train/test_multilabel.py::test_reg_mllm` · CUDA L2 · [双侧复核证据](../support/evidence/cuda-unit-316943.md)
- `tests/train/test_multilabel.py::test_reg_llm` · CUDA L2 · [双侧复核证据](../support/evidence/cuda-unit-317142.md)
- `tests/test_align/test_template/test_llm.py::test_qwen3` · CUDA L2 · [双侧复核证据](../support/evidence/cuda-unit-317143.md) · `257281.0` → `317143.0` · 历史修复配置 [`257281.0` → `278082.0`](../support/evidence/a-astra2-qwen3-4b-profile-20261219.md) · [RoPE 313154.0](../support/evidence/cuda-unit-313154.md)
- `tests/train/test_sft.py::test_template` · CUDA L2 · [双侧复核证据](../support/evidence/cuda-unit-318391.md)
- `tests/test_align/test_template/test_audio.py::test_qwen_audio` · CUDA L2 · [双侧复核证据](../support/evidence/cuda-unit-318643.md)
- `tests/test_align/test_template/test_audio.py::test_xcomposer2d5_ol` · CUDA L2 · [双侧复核证据](../support/evidence/cuda-unit-318883.md)
- `tests/general/test_model.py::test_qwen2` · CUDA L2 · [双侧复核证据](../support/evidence/cuda-unit-319146.md)
- `tests/train/test_ppo.py::test_rm` · CUDA L2 · [双侧复核证据](../support/evidence/cuda-unit-319199.md)
- `tests/train/test_cls.py::test_llm` · CUDA L2 · [双侧复核证据](../support/evidence/cuda-unit-319537.md)
- `tests/train/test_liger.py::test_sft` · CUDA L2 · [双侧复核证据](../support/evidence/cuda-unit-320155.md)
- `tests/test_align/test_template/test_tool.py::test_deepseek_r1_distill` · CUDA L2 · [双侧复核证据](../support/evidence/r1-tool-l2-317722.md) · `313335.0` → `317722.0` · [Jinja 已给天气结果的回复 · 计时](../support/evidence/r1-tool-timing-322338.md)
- `tests/test_align/test_template/test_vision.py::test_internvl2_phi3` · CUDA L2 · [双侧复核证据](../support/evidence/phi3-eager-v2-279445.md)
- `tests/test_align/test_template/test_vision.py::test_got_ocr_hf` · CUDA L2 · [双侧复核证据](../support/evidence/f-astra3-got-ocr-l2-profile-20261220.md)
- `tests/test_align/test_template/test_vision.py::test_ovis_ocr2` · CUDA L2 · [双侧复核证据](../support/evidence/f-astra3-ovisocr2-l2-profile-20261220.md)
- `tests/test_align/test_template/test_vision.py::test_internvl2_5_mpo` · CUDA L2 · [双侧复核证据](../support/evidence/mpo-image-326461.json)
- `tests/train/test_freeze.py::test_lora_aligner` · CUDA L2 · [双侧复核证据](../support/evidence/cuda-unit-326553.md)
- `tests/test_align/test_template/test_llm.py::test_deepseek_r1_distill` · CUDA L2 · [双侧复核证据](../support/evidence/e-astra3-deepseek-r1-profile-20261217.md)
- `tests/train/test_ppo.py::test_rm` · CUDA L3 · [训练与优化器状态](../support/evidence/cuda-unit-319199.md)
- `tests/train/test_freeze.py::test_lora_aligner` · CUDA L3 · [训练与优化器状态](../support/evidence/cuda-unit-326553.md)
- `tests/test_align/test_template/test_llm.py::test_qwen2_5` · CUDA L4 · [同卡推理测量](../support/evidence/a-astra2-qwen25-7b-1m-l4-20261221.md)
- `tests/test_align/test_template/test_vision.py::test_minicpmo` · CUDA L4 · [同卡推理测量](../support/evidence/f-astra2-minicpmo-image-l4-20261221.md)
- `tests/test_align/test_template/test_vision.py::test_internvl3_9b` · CUDA L4 · [同卡推理测量](../support/evidence/b-astra3-internvl3-9b-l4-20261221.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_deepseek_vl` · CUDA L4 · [同卡推理测量](../support/evidence/g-astra2-deepseek-vl-l4-20261221.md)
- `tests/test_align/test_template/test_vision.py::test_minicpmv4_5` · CUDA L4 · [同卡推理测量](../support/evidence/f-astra2-minicpmv45-l4-20261221.md)
- `tests/test_align/test_template/test_llm.py::test_skywork_o1` · CUDA L4 · [同卡推理测量](../support/evidence/a-astra2-skywork-o1-l4-20261221.md)
- `tests/test_align/test_template/test_agent.py::test_llama3` · CUDA L4 · [同卡推理测量](../support/evidence/g-astra2-llama3-agent-l4-20261221.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_internvl2` · CUDA L4 · [同卡推理测量](../support/evidence/g-astra2-internvl2-l4-20261222.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_internvl2_5` · CUDA L4 · [同卡推理测量](../support/evidence/g-astra2-internvl25-l4-20261222.md)
- `tests/test_align/test_template/test_vision.py::test_minicpmv4_6` · CUDA L4 · [同卡推理测量](../support/evidence/f-astra2-minicpmv46-l4-20261223.md)
- `tests/test_align/test_template/test_vision.py::test_mistral_2512_thinking` · CUDA L4 · [同卡推理测量](../support/evidence/b-astra2-ministral-reasoning-l4-20261223.md)
- `tests/test_align/test_template/test_vision.py::test_mistral_2512` · CUDA L4 · [同卡推理测量](../support/evidence/b-astra2-ministral-instruct-l4-20261223.md)
- `tests/export/test_quant.py::test_lora_merge_export_minimal` · CUDA L3 · [两步训练及优化器状态](../support/evidence/b-merge-training-logits-20261223.md)
- `tests/train/test_sft.py::test_full_sft_minimal` · CUDA L3 · [单步更新与检查点读回](../support/evidence/a-full-sft-state-20261217.md)
  281215.0 和 281219.0 的初值和输入匹配，词元准确率为 70/93 和 69/93。281282.0 在带偏置线性层前向禁用 split-K 后对齐全部 24 层输出。281284.0 和 281288.0 的受控对照中，超差梯度值由 6501 个降至 101 个，零值位置仍相差 53 处。数学 SDPA 回放 285189.0 在更新前与 281883.0 的 494,032,768 个梯度值逐值一致。285915.0 使用归档梯度，14,281,984 个 logits 完全一致，更新参数均在容差内且零值位置一致。291629.0 在数学 SDPA 下使用自身反向梯度，完成更新、保存和评估，通过单步训练 L2。
<a id="c-topk4-cuda-20261208"></a>

### C 组：4 项 top-k CUDA 输出设备配置

独立 PyTorch 与 Jittor 在 CUDA 设备夹具下均通过四项原断言，输出对照一致且 Jittor fallback 为零。组装仍在 CPU 完成后输出到 CUDA，不宣称内部全 GPU 或 L4 通过。其余 C 组 GPU 候选继续开放。[配置与证据](../support/evidence/c-topk4-cuda-20261208.md)

<a id="c-merged-linear-cuda-20261208"></a>

### C 组：MergedLinear CUDA 配置功能通过

独立 PyTorch 与 Jittor 均通过激活、停用、重启与合并原断言，操作数为 CUDA，Jittor fallback 为零。原L1保留，共享初始化的受控L2在下文通过；不扩展性能结论，C组其余缺项继续开放。[配置与证据](../support/evidence/c-merged-linear-cuda-20261208.md)

<a id="c-adapter-peft-cuda-20261208"></a>

### C 组：Adapter 与 PEFT CUDA 配置功能通过

独立双后端均通过 CUDA 原断言，Jittor fallback 为零。保留原L1；Adapter前向L2在下文通过，PEFT LoRA数值缺项继续开放。[配置与证据](../support/evidence/c-adapter-peft-cuda-20261208.md)

<a id="c-swift-forward4-cuda-20261208"></a>

### C 组：四项 Swift CUDA 配置前向通过

两后端均通过原 CUDA 断言，Jittor fallback 为零。共享初始化的受控对照已通过 L1/L2；此前各自初始化的记录保留。[证据](../support/evidence/c-swift-forward4-l2-cuda-20261208.md)

<a id="d-infer-cli-stream-cuda-20261208"></a>

### D 组：CLI 与多模态 CUDA 功能 L1

四条原节点的原生与 Jittor 功能侧通过：两种 CLI 模板、文本流及非流式文本/图像请求，参数和 logits 在 CUDA，Jittor fallback 为零。私有 fixture/生成边界条件保留；默认依赖与 L2 仍未验。流式原例只消费文本。[配置与证据](../support/evidence/d-infer-cli-stream-cuda-20261208.md)

<a id="d-minimind2-original-l2-20261211"></a>

### D 组：MiniMind2 原冻结提示完整 L2

复用 Native242260.0/Jittor243323.0 的原 pytest L1。候选255838.1在单张RTX4090上完成原25token FP16提示，6400个logits与Native242345.0逐位一致，fallback0，原0.01/0.01预算不变；57项SiLU CUDA门禁均通过。保留任务私有RMS/SiLU/官方Flash配置边界；L3不适用，不新增L4或默认安装信用。[验收证据](../support/evidence/d-minimind2-original-l2-20261211.md)

<a id="d-qwen15-original-l2-20261211"></a>

### D 组：Qwen1.5 GPTQ 原两提示完整 L2

复用原pytest L1 Native242461.0/Jittor244340.0。候选255918.0在单张RTX4090上完成原两提示，两组各151936个logits均逐位同Native244952.0；fallback0，168个真实GPTQ层、48次官方Flash调用，57项SiLU门禁通过。原0.01/0.01预算及私有mean/rsqrt/RMS/SiLU/Flash条件保留；不新增L3/L4或默认安装信用。[验收证据](../support/evidence/d-qwen15-original-l2-20261211.md)

<a id="d-reward-gptq-fixed-500-20261208"></a>

### D 组：限定8192的Reward GPTQ产物L2

限定8192产物通过该配置功能L1与原冻结500对质量预算；不覆盖原32768配置。保留私有分支、加载器条件及旧失败；不重复增加 L1 计数，不外推默认版本或性能。[证据](../support/evidence/d-reward-gptq-fixed-500-20261208.md)

<a id="d-reward-original32768-frozen500-20261212"></a>

### D 组：Reward原32768完整导出与冻结500验收

原32768/256完整导出257117.0及独立产物评测257117.1各用单张RTX4090通过；144次完整长度前向，fallback0。531份张量载荷（含全部480份量化数组）同Native，两份500对完整评分文件SHA相同；准确率0.714、差值0、bootstrap区间[0,0]、Spearman1.0，原预算不变。归档传输257117.2用卡0，qh00另行回读全部成员并重算指标。D组20/20适用GPU项完成；5个CPU-only项保留不补测。适用记录的私有核心/SLEEF/Efficient Attention前置，不外推默认安装或L4。[验收证据](../support/evidence/d-reward-original32768-frozen500-20261212.md)

<a id="d-reward-original32768-20261210"></a>

### D 组历史记录：Reward原32768功能通过与质量失败

Native251902.0与候选253822.0各用一张RTX4090通过未修改32768/256完整导出。独立冻结500评测254034.0失败：差值-0.006，CI[-0.028,0.016]，低于原下界-0.02。8192通过记录单列；不新增完整节点、默认安装或性能验收。[证据](../support/evidence/d-reward-original32768-functional-quality-20261210.md)

<a id="d-maxmemory-original-cuda-20261209"></a>

### D 组：原官方MaxMemory CUDA交互

原函数Native251944.0与候选251944.1完整交互通过，实配两张RTX4090。原sequential映射将模型参数/前向放逻辑cuda:0，候选fallback0；不代表50GB物理显存或两卡分布计算。[证据](../support/evidence/d-maxmemory-original-cuda-20261209.md)

<a id="d-vlm-nf4-original-cuda-20261209"></a>

### D 组：修复后的原官方NF4 CUDA导出

原函数251853.1通过，196次真实CUDA NF4量化、1710项完整持久状态、fallback0。记录私有原生序列化补丁及16项实际回归；不计推理质量、独立数值对齐或默认依赖通过。[证据](../support/evidence/d-vlm-nf4-original-cuda-20261209.md)

<a id="d-sglang-pair-original-cuda-20261209"></a>

### D 组：SGLang交互与完整批量原官方CUDA

两条原函数通过：原CLI Hello得到非空问候，原批量20请求完整执行两次。170个BF16参数和实际logits在CUDA、worker fallback0；不计事实质量、独立数值对齐或默认依赖通过。[证据](../support/evidence/d-sglang-pair-original-cuda-20261209.md)

<a id="d-sglang-stream-original-cuda-20261209"></a>

### D 组：SGLang原流式CUDA函数

复用原生原例；候选251750.0原函数通过，170个BF16参数和实际logits在CUDA、worker fallback0。不计非空内容、独立数值对齐或默认依赖通过。[证据](../support/evidence/d-sglang-stream-original-cuda-20261209.md)

<a id="d-plain-full100-original-cuda-20261209"></a>

### D 组：完整100请求原官方CUDA推理

原函数在251668.3通过：100条有效物化回复，339个BF16参数/logits在CUDA，fallback0。新增一项L1，独立数值对齐未测。[证据](../support/evidence/d-plain-full100-original-cuda-20261209.md)

[Qwen-VL-Chat](../support/evidence/cuda-unit-313979.md) · CUDA v2 限定验收 299802.0 首轮和 324833.0 修复后的图片轮。两轮回复均与原生 295410.0 一致。旧图片回复未通过质量检查，未重跑 pytest，不声明逐张量对齐。

[Qwen2-VL 预训练](../support/evidence/pt-vision-pair-318038.json) · 318038.0 在单张 RTX 4090 上对比冻结投影开启和关闭输入梯度时的首个视觉块。首差出现在 LayerNorm，1,884,160 个值中有 527,756 个不同，最大绝对差约 1.431 × 10⁻⁶。两份缓存内核的归约次序不同，实际调用路径待核。未更新参数，不计入通过数。

[Transformers 部署](../support/evidence/transformers-dataset-318977.json) · 原生 318977.0 与 [Jittor 325739.0](../support/evidence/cuda-unit-325739.md) 各 1,000 条响应均包含候选项。首候选文本为空或缺失的分别有 514 和 523 条。原例打印响应数量，未评估答案质量。

[LMDeploy 批量部署](../support/evidence/cuda-unit-318900.md) · 原生 311470.0 和 Jittor 318900.0 各返回 1,000 条带候选的响应。补采 326460.0 和 326475.0 的首候选分别有 558 和 556 条为空。两端各有 13 条报告 257 个生成词元，超过请求的 256。仅验收批量响应数量功能。

[批量部署](../support/evidence/dataset-vllm-pairs-324807.json)在 Swift vLLM（306505.0、306982.0）和直启 vLLM（306504.0、324807.0）两条路径通过。四次均打印 1000，每条请求均返回 HTTP 200 和非空 choices。候选端采用逐次检查回退的 eager 配置。验收仅覆盖批量接口。原生 306504.0 在全部回复完成后的关停阶段记录 EngineDeadError。

[Qwen2 数据集部署](../support/evidence/dataset-usage-306982.json)两端各完成 1,000 个请求，提示词元总数均为 154,531。原生 306505.0 生成 29,937 个词元，Jittor 306982.0 生成 29,098 个。日志缺逐条回复，注意力和采样后端也不同。仅计功能证据。

[Qwen2-7B 分布式推理](../support/evidence/qwen2-distributed-inference-330269.json) · 各次分布式运行均使用四张 RTX 4090。test_dataset_ddp 原生 329265.0 在批量 64 时第 1 号进程显存不足。限定批量 16 后，原生 329689.0 返回全部 1,000 条，候选 329734.0 在 90 分钟后超时。test_dataset_mp_ddp 原生 328759.0 完成两个各 500 条的分片。候选 329538.0 跨卡拼接失败，329651.0 在 60 分钟后超时。两项候选日志均无完整分片记录。单卡诊断 330269.0 核对了前 16 条提示词和标签，限时内完成 34 次前向调用。两项均未验收。


<a id="qwen2-test-vllm-origin-306856"></a>

[Qwen2 直接启动 vLLM](../support/evidence/cuda-unit-306856.md) · 274249.0 与 306856.0 的官方原例通过 CUDA L1。模型发现、普通及流式请求均成功。限定补验 327566.0 与 329965.0 的 42 个所选词元和概率相同，一处前五候选同分换序。 两端均答 28622，正确值为 28782。原例未断言算术或跨端概率一致性。

<a id="qwen2-test-vllm-306867"></a>

[Qwen2 Swift vLLM 部署](../support/evidence/cuda-unit-306867.md) · 274132.0 与 306867.0 的官方原例通过 CUDA L1。模型发现、普通及流式请求均成功，42 个所选词元一致。概率数值和前五顺序存在差异，未授予 L2。 两端均答 28622，正确值为 28782。原例未断言算术或跨端概率一致性。
[Qwen2 部署概率对照](../support/evidence/deploy-logprobs-274132.json)复用原生 274132.0 与 Jittor eager 306867.0 的日志。普通和流式各 21 个词元（含结束符）均相同。所选词元的 logprob 分别有 6 个和 2 个完全一致，最大绝对差分别为 0.031574 和 0.057778。两种请求各有 19 个位置的前五候选顺序一致。两端都将 123 × 234 答成 28622，正确值为 28782。原例未断言算术结果。直接启动服务的 274249.0 和 306856.0 未打印概率。仅登记功能结果。

[候选词元间的对数概率差](../support/evidence/deploy-logprob-gaps-306867.json)从首个词元起就不同。普通和流式请求各有 19/21 个位置无法用统一偏移和最终 FP32 舍入解释。第 17 个位置两端均把错误数字 6 排在第一，正确数字 7 排在第三。两端注意力与采样后端不同，现有日志不足以确定原因。

[直启服务补采](../support/evidence/deploy-probabilities-326423.json) · 原生 326422.0 和 Jittor 326423.0 各自复现了同后端 Swift 的全部 42 行概率记录。原生对照 326428.0 启用 eager、Triton 注意力和内置采样后，与 306867.0 所选对数概率最大绝对差为 0.056635，前五候选顺序仍有 3 处不同。

[同一后端的普通与流式请求](../support/evidence/deploy-request-modes-306867.json)返回的 21 个词元均一致。原生 PyTorch 有 20 个位置、Jittor 有 18 个位置的相对分数无法用统一偏移和最终 FP32 舍入解释，均包含首位。流式请求还指定了 `top_k=20` 和 `top_p=0.8`，因此无法单独判断流式输出的影响。

[Qwen2-VL 填充方式对照](../support/evidence/padding-mllm-282726.json)按原例顺序统计五组推理设置之间的回复一致数，每组 20 条。原生 282726.0 通过 pytest，一致数为 17、15、17、16、16。Jittor 283017.0 保存左填充检查点后在推理时崩溃。复用左右填充检查点的四次独立推理得到 16、18、18、16、18。这些计数衡量各后端内部的回复一致性。[Jittor 完整 pytest 325251.0](../support/evidence/cuda-unit-325251.md) 后续通过，一致数为 14、15、20、15、14。跨后端数值对齐仍待验证。

[填充方式与检查点对照](../support/evidence/padding-mllm-deltas-283471.json) · 四份第 124 步检查点的种子均为 42。合并比较 196 个 LoRA 权重增量，左右填充间的余弦相似度在 PyTorch 为 0.9753，在 Jittor 为 0.9750。固定填充方向跨后端比较，左右两组均为 0.0152。推理前保存的权重已出现差异。四次训练打印的 147 个词元及标签一致，未记录完整首批。两端独立 CPU 构造的 196 个初始 A 矩阵逐位一致，实际训练时的初始化仍待核对。

[填充训练更新](../support/evidence/padding-mllm-updates-283471.json) · 从第 100 步到第 124 步，左右填充各有 392 个 Jittor LoRA 张量发生变化。第 124 步每侧的 196 个 A 矩阵各有至少一个坐标与 PyTorch 相差 0.02328 以上，超过相同初值、理想 AdamW 和余弦学习率假设下的差异上界 0.01352。推理崩溃仍未解决。

[Qwen2-VL 初始化对照](../support/evidence/padding-mllm-meta-283471.json) · 加入模型结构后，PEFT 在两端按相同顺序创建了 196 个模块，但全部 LoRA A 初始矩阵均有差异。Jittor 单独在 CPU 构造视觉 Conv3d 就复现了构造完整模型结构后的随机状态和首个 A 矩阵。PyTorch 将该权重保留在 meta 设备，随机状态未变。这项离线对照无法确定推理崩溃的原因。

<a id="d-logprobs-original-cuda-20261209"></a>

### D 组：两条 logprobs CUDA 原函数

复用原生参考，两条候选原函数通过；339个BF16参数/logits在CUDA，fallback0。返回2067个概率标量均有限，每token两个top候选。本批新增两项L1，不计独立概率数值对齐或性能通过。[证据](../support/evidence/d-logprobs-original-cuda-20261209.md)

<a id="d-logprobs-native-cuda-20261208"></a>

### D 组：logprobs 原生参考阶段

此前原生参考阶段；候选原函数与返回概率字段现已由上方12月9日记录补齐。本历史段落本身不增加计数。[限定配置与证据](../support/evidence/d-logprobs-native-cuda-20261208.md)

<a id="c-swift-state-cuda-20261208"></a>

### C 组：五项 Swift 保存重载 CUDA 原例

五项双端 L1 原例通过，候选 fallback 为零。数值范围及原控制流断言限制见证据；BF16 L1 已在下文通过，独立BF16 L2继续开放。[证据](../support/evidence/c-swift-state-cuda-20261208.md)

<a id="c-neft-cuda-20261208"></a>

### C 组：NEFT 与 NEFT-LoRA CUDA 功能通过

独立双后端均通过原 CUDA 断言，候选 fallback 为零。限定 L1 功能证据；尚未建立跨框架逐值输出对齐。[证据](../support/evidence/c-neft-cuda-20261208.md)

<a id="c-peft-reload-cuda-20261208"></a>

### C 组：PEFT 重载、AdaLoRA 与 dtype CUDA 原例

三项双端原例 L1 通过，比较操作数为 CUDA，候选 fallback 为零。不宣称独立跨框架逐值对齐。[证据](../support/evidence/c-peft-reload-cuda-20261208.md)

<a id="c-extra-state-vit-cuda-20261208"></a>

### C 组：Extra-state 与 ViT CUDA 原例

三项双端原例 L1 通过，CUDA 比较、候选 fallback 为零。下文新增两项 extra-state classifier L2 通过；ViT关闭TF32的L2在下文通过；旧默认精度失败保留。[Evidence / 证据](../support/evidence/c-extra-state-vit-cuda-20261208.md)

<a id="c-part-cuda-20261208"></a>

### C 组：Part CUDA 原例

双端 L1 通过，保留原 meta 恢复及 CUDA 比较；独立 L2 和运行时公开落地仍未完成。[Evidence / 证据](../support/evidence/c-part-cuda-20261208.md)

<a id="c-switching-cuda-20261208"></a>

### C 组：多适配器切换 CUDA 原例

双端 L1 通过，保留原 meta 卸载及两次 CUDA 比较，覆盖默认线程配置；独立切换L2在下文通过，运行时公开落地未完成。[Evidence / 证据](../support/evidence/c-switching-cuda-20261208.md)

<a id="c-extra-state2-l2-cuda-20261208"></a>

### C 组：两项 Extra-state CUDA L2 通过

原 classifier 持久化张量双端独立捕获并严格逐值相等，复用 L1；无梯度、训练或性能扩展结论。[Evidence / 证据](../support/evidence/c-extra-state2-l2-cuda-20261208.md)

<a id="c-switching-l2-bf16-cuda-20261208"></a>

### C 组：切换 CUDA L2 与 BF16 L1

四组已留存 CUDA 操作数独立数值对照通过；BF16 原例以真实 BF16 CUDA logits 通过。运行时发布及BF16独立L2继续开放。[Evidence / 证据](../support/evidence/c-switching-l2-bf16-cuda-20261208.md)

<a id="c-merged-adapter-l2-cuda-20261209"></a>

### C 组：MergedLinear与Adapter CUDA L2

两项原例共享原生初始化，14组CUDA操作数独立数值对照通过，复用L1不重复计数。[Evidence / 证据](../support/evidence/c-merged-adapter-l2-cuda-20261209.md)

<a id="c-peft-reload-l2-cuda-20261209"></a>

### C 组：PEFT LoRA reload CUDA L2

144组CUDA原始操作数独立对拍完全一致，复用既有L1。[Evidence / 证据](../support/evidence/c-peft-reload-l2-cuda-20261209.md)

<a id="c-part-l2-cuda-20261209"></a>

### C 组：Part CUDA L2

22组原始CUDA操作数独立对照通过，覆盖保存的768x768 Part权重及适配器卸载／切换logits。[Evidence / 证据](../support/evidence/c-part-l2-cuda-20261209.md)

<a id="c-neft-l2-api-cuda-20261209"></a>

### C 组：NEFT-LoRA CUDA L2 与负向 API 原断言范围

NEFT-LoRA的154组原始操作数独立对照通过；复用两项仅含API断言的GPU原例并注明断言局限。[Evidence / 证据](../support/evidence/c-neft-l2-api-cuda-20261209.md)

<a id="c-multiple-adapters-l2-cuda-20261209"></a>

### C 组：多适配器 CUDA L2

全部240组原始适配器状态操作数在原生实际初始化控制下独立对照逐字节一致。[Evidence / 证据](../support/evidence/c-multiple-adapters-l2-cuda-20261209.md)

<a id="c-peft-state-find-cuda-20261209"></a>

### C 组：PEFT状态CUDA L2与模型查找

548组原始PEFT状态操作数逐字节一致；模型查找原例的201个参数、2个buffer和12个query模块均在CUDA。查找协议不计数值L2。[Evidence / 证据](../support/evidence/c-peft-state-find-cuda-20261209.md)

<a id="c-neft-plain-l2-cuda-20261209"></a>

### C 组：普通NEFT CUDA L2

原生实际噪声重放下，800组原始NEFT操作数独立对照全部通过。[Evidence / 证据](../support/evidence/c-neft-plain-l2-cuda-20261209.md)

<a id="c-peft-ada-dtype-dora-cuda-20261209"></a>

### C 组：AdaLoRA、dtype与DoRA CUDA L2

2104组原始完整操作数独立对照全部通过；DoRA派生magnitude不重放。[Evidence / 证据](../support/evidence/c-peft-ada-dtype-dora-cuda-20261209.md)

<a id="abc-unit-acceptance-20261209"></a>

### A/B/C 组官方单测验收

台账收录 A、C 组既有证据，并补登记 B 组三项 CUDA L1 原例。[验收台账](../support/unit-acceptance-ledger-20261209.md#abc-unit-acceptance)

<a id="efg-unit-acceptance-20261209"></a>

### E/F/G 组官方单测验收

台账记录 11 个官方节点。本次将两项已核实的 Jittor CUDA 原例 Janus 和 LLaVA-OneVision 纳入 CUDA L1。[验收台账](../support/unit-acceptance-ledger-20261209.md)

G 组五项 Agent 模板 CPU-only 原例已逐份复核 JUnit 与退出码，5/5 通过、用卡 0，不计 CUDA L1。[CPU 验收证据](../support/evidence/g-cpu-agent-five-20261214.md)

<a id="c-approved-precision-l2-cuda-20261209"></a>

### C 组：FP32 注入与 ViT CUDA L2

统一FP32精度协议下，150组原始操作数独立对照全部通过；此前BF16保存重载失败保留；后续限定验收见下文。[Evidence / 证据](../support/evidence/c-approved-precision-l2-cuda-20261209.md)

<a id="c-bf16-injection-l2-cuda-20261209"></a>

### C 组：BF16 注入 CUDA L1/L2

限定公开源码上，官方原断言及146组独立操作数全部通过。C组GPU33项、主机63项，5项官方跳过。[Evidence / 证据](../support/evidence/c-bf16-injection-l2-cuda-20261209.md)

[七组最新验证记录](../support/evidence/seven-group-unit-sync-20261209.md)

D 组原例GPU验收仅覆盖十三个未缩减原工作量的配置；Reward的8,192块质量单列；该证据对应历史 D 组 23 个责任标识。[范围与证据](../support/evidence/d-maxmemory-original-cuda-20261209.md)


| 配置 / 设备 | 选择依据与复现命令 | 状态 / 限制 |
|---|---|---|
| 选定官方主机节点 / CPU | 各批原工具与 CLI 见[执行摘要](#execution-results)；未发布包装器及无法还原的原命令已标记。见[测试说明](testing.md)。 | 部分验证; 原始日志仓外留存 |
| 选定官方节点 / NVIDIA CUDA | 原工具、CLI 与独立参考见[执行摘要](#execution-results)；参见[测试说明](testing.md)。 | L1 290, L2 146, L3 11, L4 33; 等级有交集；整行仍未验收 |

参数化用例按去重后的实际收集节点计数；等级有交集，L4 为配套性能对照。历史限定结果不证明当前默认固定版本通过。

[上游源码索引](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests)（源码，非运行证据）· [执行摘要](#unit-execution-summaries) · [测试说明](testing.md)

<a id="unit-execution-summaries"></a>

### 执行摘要

<a id="unit-execution-general"></a>

#### 消息预处理与模型加载

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/general/test_data_preprocess.py`。

选定 CPU/主机：14；CUDA L1/L2/L3/L4：1/0/0/0。原始 Jittor/原生批次：[Jittor data-preprocess7-candidate-v1-official · 7/0/0](#execution-data-preprocess7-candidate-v1-official), [PyTorch data-preprocess7-native-v1-junit · 7/0/0](#execution-data-preprocess7-native-v1-junit), [Jittor messages-host4-candidate-v1-official · 4/0/0](#execution-messages-host4-candidate-v1-official), [PyTorch messages-host4-native-v1-junit · 4/0/0](#execution-messages-host4-native-v1-junit), [Jittor provider-messages-host3-candidate-v1-official · 3/0/0](#execution-provider-messages-host3-candidate-v1-official), [PyTorch provider-messages-host3-native-v1-junit · 3/0/0](#execution-provider-messages-host3-native-v1-junit); 待补。原始日志仓外留存；源码链接单独不构成执行证据。

<a id="unit-execution-infer"></a>

#### 推理与请求限制

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/infer/test_infer_engine_limits.py; tests/infer/test_transformers_engine.py`。

选定 CPU/主机：3；CUDA L1/L2/L3/L4：3/0/0/0。原始 Jittor/原生批次：[Jittor cpu-logic-candidate · 6/0/0](#execution-cpu-logic-candidate), [PyTorch cpu-logic-oracle · 6/0/0](#execution-cpu-logic-oracle); [Jittor transformers-engine-candidate · 0/0/0 · 收集错误](#execution-transformers-engine-candidate), [Jittor transformers-engine-candidate-v2 · 0/0/0 · 收集错误](#execution-transformers-engine-candidate-v2), [Jittor transformers-engine-candidate-v3 · 0/0/0 · 收集错误](#execution-transformers-engine-candidate-v3), [Jittor transformers-engine-candidate-v5 · 3/0/0](#execution-transformers-engine-candidate-v5), [PyTorch transformers-engine-oracle · 3/0/0](#execution-transformers-engine-oracle), [PyTorch transformers-engine-oracle-placement-v2 · 3/0/0](#execution-transformers-engine-oracle-placement-v2)。原始日志仓外留存；源码链接单独不构成执行证据。

<a id="unit-execution-llm"></a>

#### LLM 模板推理

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/llm/test_template.py; tests/llm/test_custom.py`。

选定 CPU/主机：0；CUDA L1/L2/L3/L4：2/1/0/1。原始 Jittor/原生批次：[PyTorch gptq-native-original · 1/0/0](#execution-gptq-native-original), [Jittor gptq-jittor-original · 1/0/0](#execution-gptq-jittor-original), [Jittor a-nemotron-supported-profile-original-262933 · 1/0/0](#execution-a-nemotron-supported-profile-original-262933)。原始日志仓外留存；源码链接单独不构成执行证据。

MiniMind2 既有原例已复核：原生 Step 242260.0 与 Jittor Step 243323.0 在同一张 RTX 4090 上各通过 1/1，候选回退为零。运行使用明确记录的私有资产解析、旧 minimind 注册别名和导入补全，不代表默认环境支持。冻结 logits 的 L2 仍失败（121/6400）；不授予整项或性能通过，不调整聚合计数。见[限定原例证据](../support/evidence/a-minimind-existing-original-20261208.md)。 下一Nemotron缺项260670.0已在qh04、1×4090实际运行。申请前11份精确资产（含8381129342字节权重）全SHA、依赖/CLI与15792份缓存身份已核；旧同配置steady peak约8.4GB，仅作排程依据。Native旧15-token/33stage/logits严格复现，17个全token内部边界约5.1MB，观察前后logits/stages逐字节一致。当前448c771 Candidate在同分配初始化；旧700275来源单列，不伪称同一基线，不重跑已验L1/L4。完整42／剩余66不变。 260670.0（qh04，1×4090）Native旧输入/33stage/logits及17边界观察器保真已过；Candidate在模型加载时触发32GiB主机cgroup OOM，MaxRSS33524940KiB，未进入前向，不记数值失败或GPU显存OOM。260700.0（qh10，1×4090）完成Native公开首Norm自身重放与真实aten GPU统计：FP16/FP32的mean/rstd相同，使用该统计量的分步仿射有57个FP16差异，最后一次IEEE FMA则全部46080个FP32/FP16值严格复现。260711.0（qh04，1×4090）原核及只读统计观察器严格等公开输出、fallback0；实际Jittor统计下，任务局部FMA使58个差异降为3个，Native统计加FMA为0。所有原件逐SHA核验；这些是诊断，不授官方L2。最小候选33d0587只使CUDA推理LayerNorm的仿射步骤显式FMA，保留归约及双精度溢出回退，新增公开接口的两种行布局/F16/F32回归，尚未GPU验收或发布源码。260745.0已在qh04、1×4090、64GiB主机内存运行：先四项CUDA源码回归和公开算子硬门，过后只补Candidate原15-token/FP16模型并复用Native260670.0，再跑Source Core CUDA；Core/Smoke未通过不冒称发布门已过。完整42／剩余66不变。 260745.0（qh04，1×4090）终态FAILED1:0：三项原CUDA回归通过、零跳过；新增回归在“输入必须区分舍入路径”的检查失败，尚未比较输出，原模型和Source Core均未启动。问题是新测试系数未覆盖实际GPU的舍入边界。df9765b只调整新回归的输入系数，所有断言、生产核和原三项测试不变；CPU验证目标倒数附近四个FP32值均有FMA/分步差异。260762.0已在qh04、1×4090、64GiB主机内存实际运行，只补新增用例，三项通过复用；过后同分配继续公开算子硬门、Candidate原配置L2和SourceCore。补核历史241060.0/241067.0主机峰值分别48741112/48727848KiB，原请求均64GiB；此前32GiB预设不足已登记。完整42／剩余66不变，源码仍待GPU验收与发布。 260762.0（qh04，1×4090）完成第四项CUDA回归和公开FMA算子硬门，原模型及只读观察器运行完成、逐字节保真且fallback为0；比较在参数身份门停止：四份LayerNorm参数仍FP32，Native为FP16，不计L2。查明旧已验1adf60a构造器修复未纳入当前源码，现已原样复用为8ffdc03，并新增默认/显式dtype回归4b2498c。260775.0已在qh04使用1×4090、64GiB主机内存实际运行，先验证构造器，再仅补Candidate原配置对照；Native260670与四项原回归复用。完整42／剩余66不变，Source Core/Smoke和源码发布尚未完成。 260775.0已终态FAILED1:0：原Nemo数值比较仍失败，47989/256000 logits超原atol=rtol=0.01；参数身份/观察器保真通过、fallback0。Layer21两次残差在两端各46080元素均严格等于精确求和后一次FP16舍入，不能据首次超差位置修改加法。Source Core最终为Torch CUDA234通过，Native CUDA130通过/1既有CPU回退策略冲突失败/10跳过/2预期失败；五项定向回归通过，但Core不能宣称全过，Smoke与源码发布仍待完成。 Nemo Welford诊断260886.0在qh04实际单4090失败：公开LayerNorm仍逐字节复现260711.0的FMA输出，与Native仅3个FP16元素不同；新核因任务局部自定义声明位于cuda_src而编译失败，尚未执行Welford，不能判数值失败或通过。仅将诊断声明移到cuda_header后复测；生产代码、冻结输入及容差均未改，Native260700.0统计直接复用。 v2的260900.0亦在新核执行前失败：整个核移到头部后，框架标量别名不可见。v3只将纯float结构体及辅助函数放入头部，主核保留cuda_src；两种独立CUDA语法检查在零GPU、无框架导入条件下通过，不算CUDA执行通过。 最新复测260914.0终态为COMPLETED，实际单4090；诊断完成=True。具体模式的均值、逆标准差和输出逐字节比较见JSON记录，不计官方L2/L4。 260914.0在qh04单4090以COMPLETED0:0结束，两变体的15个均值、15个逆标准差和46080个FP16输出均与260700.0原始CUDA参考逐字节一致，回退0，实际原始数组276720字节；原公开核的3个差异在任务局部Welford实验中降至0。生产修复与完整模型L2尚需独立复测，本诊断不授官方通过。 A完整42／剩余66不变，保留原完整模型L2失败与已过L1/L4。 260935.0（qh04，1×RTX4090）在基线4b2498c加两文件SHA锁定的未提交Welford补丁上，五个CUDA归一化回归全过／零跳过，公开首Norm的46080个FP16值逐字节等于Native。但原15-token完整模型L2仍失败：256000个logits有33047项超原atol=rtol=0.01，max_abs=0.0625；自身观察器保真、layer21参数指纹一致、fallback0。最后token的embedding相同，第0块输出已有394项细小差异（max_abs3.0517578125e-05），首次超容差采样阶段仍22。此为逐层线索，未证明首个内部算子；不能把首Norm修复外推整模型通过。Source Core仍在运行，结构门禁与Smoke尚未完成，源码补丁尚未提交发布。下一首块只读边界采集已离线就绪，复用这五个回归，核实际attention/mask/RoPE/cache及原参考保真后定位；同键260935仍在途，不重复提交。A完整42／剩余66不变。 终态更新：260935.0 的归一化五项 CUDA 回归通过，但整模型 L2 仍失败；Source Core 为 Native 130 过／1 失败／10 跳过／2 xfail、Torch 234 过，结构检查 1574 过／6 失败／4 跳过，layout 通过，Smoke 未跑。自有新增梯度路由登记漏项已在 Mac 修正、五条直接静态断言通过，正式复测待完成；其他失败保留，源码补丁未发布。260990.0（qh04，1×4090）两次真实分类微步的十份实际注意力反向张量逐字节一致，但393份参数梯度仍有181份不同，最高差异层为25，不能判观察器保真或归咎第26层cuDNN。261037.0（qh04，1×4090）完成首块采集：Native严格复现旧11边界；Candidate严格复现260935完整logits与stages；两端自身观察器保真、参数指纹一致、fallback0。embedding、首Norm、Q/K/V投影及cos/sin逐字节一致；首个已采差异为O投影输入174/46080个值、max_abs=6.103515625e-05。首个内部算子尚未确定，下一步无模型重放原RoPE／空DynamicCache／GQA／SDPA并先要求各端复现自身原输出。当前服务器Home可用0字节，本组没有在途CUDA作业；不申请无法可靠落盘的作业，先在Mac准备入口和保存终态，恢复条件为持久日志与证据预留空间核验通过。A完整42／剩余66，不新增官方通过。 随后空间恢复：Home离线预检可用3979345920字节，已核冻结输入、原TF源码、匹配缓存和三文件源码快照。262128.0已在qh04实际使用1张RTX4090、CUDA/NVML UUID一致，正在独占scratch初始化后执行无模型注意力重放及梯度路由正式pytest；无权重加载或下载，各端证据预算4MiB。先前0字节是已解除的空间快照，不能将本次运行中状态计为通过。

Qwen2-0.5B三个官方原例L2通过：261093.4原断言3passed/0skip，261093.5复用Native248461.0，67次forward/268数组的全部末位置全词表logits逐字节相同、最大误差0，完整参数状态、tokens/masks/positions/argmax/响应一致；1张RTX4090、零回退。本次仅L2+3，已有L1保留，私有核心集成未发布可安装版本，不增加完整节点/default安装认证。[原例L2证据](../support/evidence/b-qwen-original-l2-20261213.md)。 262128.0终态COMPLETED／0:0（qh04，1×4090）：两端无模型注意力重放均严格复现各自261037原输出，自身观察器保真；RoPE后Q/K、空缓存更新后的K/V及GQA展开后K/V全部逐字节一致，首差确定在SDPA输出174/46080个FP16值，max_abs=6.103515625e-05，该局部差异无值超过既有0.01容差。它解释首个算子边界，不等于整模型L2通过；33047个最终logits超容差的原失败保留。Candidate fallback0，每端1413120字节原件已核SHA。梯度参考路由正式pytest18项全过、零跳过，自有登记缺口已补；原Core／结构其他失败与Smoke未完成继续保留。下一步先核实际SDPA后端，Native默认路径必须复现原输出，再记录CPU profiler算子事件及受控后端差异；Candidate只读后端身份，不改数学或原测试。A完整42／剩余66。 262160.0终态COMPLETED／0:0（qh04，1×4090）：Native CPU profiler确认默认aten::_scaled_dot_product_flash_attention，强制Flash逐字节复现默认输出；Candidate实际为_cudnn_fused_attention，Flash记录no_backend两次。Native强制cuDNN及Efficient两个输出均逐字节等于Candidate原输出，完整复现此前174值差异；两端自身参考、观察器均保真，fallback0。结论是本冻结输入的后端选择数值差异，不能据此把cuDNN实现判错。原L2最终logits失败保留、计数42完整／66剩余。已核现有Flash2.8.3的2595个源／头文件共55961516字节与旧SHA全部一致，FP16 hdim128源码齐备；下一步在独占环境启用现有公开可选Flash桥接器，比较同一冻结输入与原Native默认Flash，先不改生产数学，不重跑18项路由或五项归一化通过证据。 262180.0（qh04，1×4090）终态FAILED1:0，首错是只读采集器把Flash返回的原生jittor_core.Var当成带stride()的Torch对象。FP16扩展已经构建，未观察／观察两次输出逐字节一致；已保存标量记录为相对Native104个值不同、max_abs0.000244140625、局部原容差超限0，但完整原始数组／路由未落盘，不能授L2。旧失败保留。任务局部v2仅在存在可调用stride时读取它，否则记录null及真实类名；不改生产数学或容差。下一分配先完成该微项原件采集、actualFlashhits／fallback／自身保真门槛，通过后同一分配立即加载精确模型做完整原15tokenprefix的Candidate-onlylogits／stages对照；Native261037及Source5+18直接复用。A42完整／66剩余。 262230.0（qh04，1×4090）终态完成：FP16 Flash 观察器元数据修正已验证，自身输出逐字节一致、真实 Flash 命中2次、fallback0；但与 Native 仍有104项不同。接续同分配的原15-token整模型采集命中Flash64次，256000个logits仍有30651项超原atol=rtol=0.01，max_abs=0.0625，不能计L2通过。262274.0（qh04，1×4090）失败于任务观察器新增的生成buffer逐字节门槛，两次自身logits的SHA相同，但当次参数指纹尚未落盘，原断言未执行。纯文件复核历史257281：399参数全字节一致，唯一FP32 rotary buffer仅一个值差2.9103830456733704e-11，满足既定FP32容差；此历史核验不能替代当前参数证据。v2先保存当前原件，再严格核参数字节与既定buffer浮点容差，BF16 logits门槛保持不变。262390.0已在qh04实际使用1×4090运行，复用Native参考，不重跑已过L1。另从Native固定提交的上游构建文件查明其Flash带UNFUSE_FMA，而当前Candidate默认未带；262355.0在qh04实际使用1×4090，只增加这一任务局部编译宏并核编译对象，微算子先要求字节复现，成功才在同分配继续整模型。该宏尚未证明是完整根因，生产源码未改。两个在途Step均不计通过；A完整42／剩余66。 262355.0（qh04，1×4090）终态COMPLETED0:0，实际6个CUDA编译单元核实只增UNFUSE_FMA。注意力微重放及整模型中第0块的所有已采内部边界均逐字节等于Native，自身观察器保真且fallback0；但完整15-token前缀的256000个logits仍有46256项超原0.01容差，max_abs0.0625，L2仍失败。原始逐层末token数组的stage0–3相同，stage4首差1396项；它只定位末token采样阶段，未证明更早各层完整序列一致。接续262423.0已在qh04真实分配1×4090，保留原15-token输入和两端各自整模型输出复现门槛，采第3块内部及前四块完整序列边界；不重跑原L1。Qwen3的262390.0继续运行。原cuDNN/默认Flash失败和源码待验门禁均保留，A完整42／剩余66。 262390.0（qh04，1×4090）终态COMPLETED0:0，修正后的只读采集器严格复现旧自身logits，两arm逐字节相同；当次399参数与Native逐字节相同，生成FP32buffer仅一值差2.9103830456733704e-11且满足原容差，状态指纹及39份数值数组已保存并核SHA，实际Flash命中72次、fallback0，持久数值证据约5.67MB。数值验收仍失败：151936个logits中118796项超既定BF16 rtol0.016/atol1e-5，额外原诊断guard超123749项，max_abs0.46875。38边界离线比较确认embedding相同，block00输出431项不同，其中65项超原BF16门槛，未执行原完整断言。单宏受控对照已离线就绪并提交Job262443，请求1卡，提交时实际Step及分配卡数尚未确定；该版本只增加UNFUSE_FMA，保留模型、原前缀、生成配置、两arm自身保真门槛和既定容差，旧默认编译结果保留。另有262423.0在途；A完整42／剩余66。 262423.0（qh04，1×4090）终态COMPLETED0:0，两端各自完整模型输出及观察器均字节复现，实际单宏编译核验通过。完整序列证明decoder0、1块全字节一致，第2块已有283项不同、max_abs0.0001220703125、局部0项超0.01容差；其末token恰好相同，因此旧末token采样的stage4首差不等于首个完整序列差异。第3块输入已不同，不能据其后续差异认定算子首错。整模型L2仍失败46256项。262443.0（qh06，1×4090）单宏对照终态完成，399参数、两arm自身保真、生成buffer原容差、6个实际CUDA编译单元及fallback0均核验通过；Qwen3完整embedding和第0块恢复字节一致，首差移到第1块，但logits仍100143项超原BF16门槛、额外guard超106217项，max_abs0.3125，不能计L2通过或把该宏直接发布为全局修复。接续262464.0和262496.0均已在qh04各实际使用1×4090：前者只重放Nemo第2块，后者只重放当前Qwen第1块并复用已过Native258519；均以各端原完整块输出字节复现为前置。Nemo离线提取先因错误假设存储FP16而停止，核实原checkpoint为BF16后按原运行FP16转换重提取10参数、约164MB，首错和存储/运行SHA保留；Qwen11参数约202MB沿用原切片索引，不新复制权重。单块显存4GiB为保守估算，尚非实测峰值；不重跑原L1，不改生产默认数学或容差，A完整42／剩余66。 262464.0（qh04，1×4090）两端独立第2块均字节复现各自完整模型输出，观察器及各10份FP16参数通过；输入Norm和Q/K/V投影相同，首个已采差异是o_proj输入1个FP16值、max_abs1.9073486328125e-6。接续无模型262554.0（qh04，1×4090）终态COMPLETED0:0，严格复现原注意力输出；RoPE后Q/K、缓存K/V和GQA展开全字节一致，首差已定位SDPA输出1值，fallback0、6个实际UNFUSE_FMA编译单元核验通过。固定Native也使用Flash2.8.3，5个关键头文件与当前副本字节相同；这只证明所查源码身份，不证明二进制编译选项。262496.0（qh04，1×4090）CUDA第1块及14模块采集已通过保真门槛，但启动脚本将Native链接嵌入预建目录，离线比较FileNotFound导致原Job FAILED1:0；独立恢复目录已完成原数组比较，无新GPU，失败原件保留。Qwen的Norm/QKV/QKNorm和cos/sin相同，o_proj输入1个BF16值不同，当前旋转后Q/K尚未采。已原样保存约64.9MB/1115文件的部分CUDA缓存并核全部SHA；Flash运行库本体位于另一临时路径，未包含，不能宣称完整可迁移缓存。下一单轴262629.0已在qh04真实使用1×4090：仅去除use_fast_math，保留UNFUSE_FMA、SM89、原冻结SDPA输入和容差，复用Native/旧精度输出并核GPU输入传输及自身重复；新Flash库独立重编译，原例和整模型不重跑。生产源码未改，本批诊断均非官方通过，A完整42／剩余66。 262629.0（qh04，1×4090）终态COMPLETED0:0：原冻结Q/K/V的GPU传输及自身重复字节一致，保留UNFUSE_FMA与SM89，仅去除use_fast_math后，SDPA输出与Native全字节一致，原1个FP16差异归零、fallback0，6个真实CUDA编译单元均核实无fast_math。此结论仅覆盖该冻结算子，尚非整模型或官方L2通过。接续262675.0已在qh04实际使用1×4090，按同一精度设置运行原15-token完整Candidate prefill，复用Native261037和已通过的算子门槛；精确11资产、源补丁、运行环境、空间、配额与同键去重已离线通过，不重跑Native或原L1。Qwen下一步冻结合同已核9个当前输入边界与旧Native SHA一致，引用当前262496与原Native258519，尚未采当前旋转后Q/K；该准备不占GPU。生产源码和容差未改，本批不新增官方通过，A完整42／剩余66。 262675.0（qh04，1×4090）终态COMPLETED0:0：任务局部UNFUSE_FMA／无use_fast_math组合下，原15-token完整prefill的1×256000 logits、33×3072阶段输出及已采首块边界全与Native261037逐字节一致；自身观察器保真、参数指纹和全部原数组SHA通过，实际Flash命中64、fallback0、6个CUDA编译单元无fast_math。该结果支持继续实现可审计的显式扩展构建profile，尚未用受支持生产入口完成复测，未授官方L2／新L4，旧失败保留。分类下一诊断已离线限定到layer25 checkpoint局部VJP出入口；108-row无bias LoRA不满足两条专用Lt入口，不能泛称所有Linear已排除。完整梯度观察保真未过时只报告观察图内部边界。当前唯一在途262696.0（qh04，1×4090）继续Qwen3BF16冻结core的fast原输出保真与precise对照，不重跑原Native或L1。本批A完整42／剩余66不变。 262696.0（qh04，1×4090）原失败保留：warmup实际输出BF16、cuda:0，字节复现262496且Q/K Norm一致，但采集器要求torch.bfloat16字面串，而原生Var返回bfloat16，故元数据断言失败，未运行precise阶段。仅规范化dtype身份检查，复用该fast原件与Native258611，262734.0已实际使用1×4090补缺失precise采集，不重编译重跑已采fast臂。生产候选1753e7c已落在独立干净工作树：新增显式进程opt-in构建profile，默认official保持原flags，torch_sdpa使用UNFUSE_FMA且无fast_math，绑定真实flags与构建／缓存身份，拒绝不受控后端冒充；11项离线定向结构测试与layout通过，源码尚未发布。262749.0（qh04，1×4090）正通过正式生产配置入口复测完整prefill、真实epoch／身份查询，随后执行Core／Structure／Smoke，原始失败与退出码逐项保留。生产C2与在途Qwen旧源码工作树隔离；本批尚无新官方通过，完整42／剩余66。 新增终态核证：262734.0（qh04，1张4090）Qwen3第1块attention core的53,248个输出与Native258611逐字节一致，仅为局部诊断。262749.0通过正式torch_sdpa配置入口，Nemotron原15-token prefill的全部logits与33层保存输出和Native261037逐字节一致，参数、观察器及真实运行时身份检查通过；随后源码QA遇Slurm超时，Native Core为130通过、1个保留的基线失败、10跳过、2预期失败，Torch Core已启动但未完成，Structure和Smoke未执行。262792.0的Qwen3完整四请求原断言两端均通过，但首13-token prefill有98,280个值超出固定dtype标准，后续两请求在第46个解码位置分歧，正式L2仍失败。分类262768.0与262807.0五臂均完成；262807的2,319份归档SHA全核，两观察臂有181份梯度不一致，最高已采首差是第25层q投影LoRA-B的回传G，而输入X相同；无包装基线自身亦有差异，不能归因具体原路径算子。262822.0正用1张4090定位Qwen3分层首差；源码剩余QA已提交262833、请求1卡，尚未确认实际Step。所有诊断均不新增官方通过，完整42／剩余66，源码1753e7c尚未发布。 262822.0已在qh04单张4090完成（COMPLETED0:0）：两臂严格复现262792原logits，观察器逐字节保真、399参数一致、FP32 buffer在原容差内、fallback0；embedding及block00–09全部与Native258466逐字节一致，block索引10首次483值不同（85值超原dtype容差、0值超额外guard），block12开始超额外guard。实际logits_to_keep=1、lm_head输入[1,1,2560]，不支持以输出头M13几何解释本次失败。六份真实CUDA编译元数据已保存并逐SHA核验；尚未定位具体算子，不新增L2。下一项只重放第10块的完整13-token因果输入。源码262833.0已在qh06单张4090运行，Torch Core原10文件同会话234项通过、layout通过，Structure和Smoke继续；分类父输出U／LoRA-B输出G的五臂采集已提交262859，请求1卡，尚无确认Step。完整42／剩余66保持。 262863.0（qh04，1张4090）第10块两端原输出复现及观察器保真通过，首个同输入／不同输出边界是self_attn.k_norm：完整[1,13,8,128]仅[0,0,7,84]相差1个BF16 ULP，Native为-0.016357421875、Candidate为-0.0162353515625；输入Norm、Q投影／Norm和K投影此前均一致，后续才在attention的query token5和块输出传播。下一项仅补该RMSNorm实际归约／舍入单算子证据，不重跑Flash或完整块。分类262859.0（qh07，1卡）完成，2207份归档SHA全核；第25层父投影梯度U已不同，112组G均逐字节等于实际4×U，完整393保真仍失败。新的262887.0（qh06，1卡）按参数owner／Var.id／版本精确绑定第25层实际cuDNN backward，不用调用序号、不加Tensor hook。源码262833.0终态FAILED：Core234通过、layout通过，Structure1575通过／5个已核旧原因失败／4跳过；两Smoke因缺pytest-timeout／xdist插件在收集时失败，执行0项。已用声明精确版本在A任务局部overlay显式加载并离线严格marker收集验证；262878.0（qh07，1卡）只补两个Smoke，已进入真实执行。Nemotron旧15-token最后位置[1,256000]的0.01数值判据已满足，不外推全15位置或512解码；新profile原断言与L4仍待补。完整42／剩余66，无新官方通过。 262899.0（qh04，单4090）已从实际GPU核定位宽128 RMSNorm归约分组差异：104行中36行均值、17行inverse不同，仅1个最终BF16值不同；Native转换前值恰在BF16中点，两端RNE均正确。262915.0局部vec4原型使400行的均值、inverse、转换前值及51200个输出逐字节匹配已有Native，6个独立dtype/宽度对照均过原容差；原型不计官方通过。生产修复8d551f3已提交独立C3，262954.0（qh04，单4090）正在执行Native3、Torch5与冻结数值回归，尚未发布源码分支或授予通过。分类262887.0证实cuDNN backward的输入梯度已不同，不能归因该核；262910.0精确绑定28个checkpoint，最高第27层同hidden与incoming但returned仅差1个BF16值（4.55e-13），完整393梯度保真仍失败。正式L2审计排除Native版本栈差异，但当前196个mask、匹配update及三步数值state未齐；条件参考梯度相对L2约1.73%、前向logits最大差0.078125，仅作诊断，不放宽门槛。Source Smoke262878.0两阶段均超时，保留Native两个auto-flush失败标记，未取得最终traceback或完成证明，不计通过。Nemo262917.0因manifest路径不一致在CUDA前失败；v4实际跨文件门禁已修，262933.0（qh07，单4090）正补同分配Native基线、原Candidate断言与新profile L4。完整42／剩余66，无新官方通过。 生产回归262954.0（qh04，单4090）终态FAILED1:0：Native收集3项、执行1项、通过0项，首个jt.code因helper外层#if未被函数提取器提取，留进运行函数内形成非法嵌套定义，NVCC报expected semicolon；尚无数值比较，Torch5和400行／6对照均未执行。最小修复072edcf仅将guard移入helper体，保留调用guard与原归约，独立部署C4并保留C3失败原件。真实解析器旧版提取0函数／修复后3函数；无GPU的NVCC编译旧负控制复现失败，新8个plain/fused、128/96、BF16/F32对照全部编译成功，8个legacy预处理对照保留原树且无CUDA intrinsic。生产GPU回归及原Qwen L2仍待通过，不计新信用。 Nemotron262933.0（qh07，单4090）现已COMPLETED0:0：原pytest的setup/call/teardown及default/Jinja两次512上限请求断言通过。同一真实UUID、每路径2次预热+5次测量，default耗时比2.23934、Jinja2.24503均≤3，峰值比0.999136≤2，回复全等Native；324个FP16 CUDA参数及每Candidate进程6份原编译JSON已核，fallback0。原bounded last-position[1,256000]L2复用，不重采；源码QA仍非全绿，整行发布对账待完成。RMS修复072edcf的262963.0（qh04，单4090）与分类前向262959.0（qh06，单4090）已实际运行。 Nemotron原例及全部适用GPU阶段已在公开torch_sdpa/FP16/4090配置验收并发布源码，A43完整／65剩余；原L2最后位置范围及SourceQA非全绿边界保留。详见support/evidence/a-nemotron-scoped-gpu-accepted-20261214.md。 生产RMS回归262963.0（qh04，单4090）COMPLETED0:0：Native3项、Torch5项均零跳过通过，生产模块/provider/观察器在400行的mean、inverse、舍入前值与51200个输出均逐字节匹配Native；6个独立对照过原容差，三个H96输出另与旧262915原Candidate SHA完全一致。修复072edcf已发布至PR9特性分支，草稿及核心main未合并边界保留。原Qwen缺失L2已接续262987.0（qh04，单4090），只Candidate复用Native257281完整参考。分类262959.0（qh06，单4090）两端自身旧输出、bare/observed及393参数/RNG保真通过，70数组约19.9MB全SHA；embedding全等，decoder00有效88token有358值不同、最大.015625，实际两个pooling位置该块仍相同，下一块才超原dtype诊断。262991.0（qh13，单4090）只补真实mask/positions/RoPE与入口RNG配对控制，小于3MiB，不再采31边界或BWD。源码auto-flush262978.0两个原断言真实通过；旧Smoke失败未复现、上下文原因未明，仍不称整Smoke绿。A43完整／65剩余，无新的整行通过。 恢复核对：Qwen262987.0（qh04，单4090）终态FAILED21:0，原两臂断言通过，399参数／1buffer匹配；原13token请求0/2的各10步数值诊断与序列通过，37token请求1/3仍在decode46后轨迹分叉，最早首差已在prefill step0（95565个dtype诊断超限、maxabs.5）。不重跑已过请求，下一项只定位37token首差层。分类真实args262991.0（qh13，单4090）COMPLETED0:0，32原始记录2069270B全SHA核；hidden/mask/cos/sin完全一致，位置值相同但Nativeint64/Candidateint32差异保留，两个入口RNG干预控制及旧块／最终输出保真通过。实际26参数LoRA/checkpoint单块重放263244已提交请求1张4090，当前PENDING尚无Step，不重复原整模型采集。A43完整／65剩余。 分类实际LoRA/checkpoint单块263244.0（s1/qh04，单4090）COMPLETED0:0，两端baseline与observed都严格复现原decoder00，26参数身份/原真实输入不变；40数组24993792B全SHA。inputNorm及Q/K/V投影全等，首差为o_proj输入2个BF16值，maxabs0.00048828125，均未超现有dtype诊断；o_proj输入已差，不据此归因投影核。下一项先核有效位置及真实RoPE后Q/K/V、SDPA边界。Qwen263259.0（qh04，另一张单4090）已启动，Native37prefill两臂严格复现257281并采新38层，Candidate继续；A43完整／65剩余，不新增官方通过。 263259.0（qh04，单4090）两端37prefill原logits／观察保真／399参数／38层采集通过，末端旧CPU比较器因LongTensor/FloatTensor注解命名空间字符串不同FAILED1:0；原失败保留。独立CPU-v2仅规范这两个公开注解别名，真实参数名/default/maskdtype负控制全部拒绝，实际输入与cache合同仍严格。新参考证明embedding全等，block00首次5563值不同、maxabs.0078125；下一仅最小单块定位，不重采完整生成。分类263286.0（qh04，单4090）COMPLETED0:0，62原始数组29263248B全SHA，原块／旧18边界／观察保真全部通过；RoPE全等、真实SDPA Q/K/V/mask/scalars相同，输出仅2BF16值不同（valid1/PAD1/selected0，dtype诊断0超限）。不凭此改生产，不继续只追2值舍入；实际provider和任务质量／同噪声更新三步缺项独立保留。A43完整／65剩余。 Qwen37token第0块最小复现263324.0（qh04，单4090）COMPLETED0:0，两端各自原块输出、观察保真及11参数前后全部通过；108数组与6份真实FA编译记录全SHA，证据约21MB。inputNorm/QKV/QKnorm/postRoPE全等，首差在SDPA输出：QKV逻辑值一致，852/151552值不同、maxabs.00048828125、dtype诊断4超限而附加guard0超限。当前未记录SDPA非张量实参，保存stride属于clone后布局，不能假称live输入契约全部相同；下一仅补live布局/mask/scale/dropout/causal/GQA小记录及自身输出门，不重采14模块或完整模型，不凭此改数学。A43完整／65剩余。

A组两条CPU原例数据集/工具消息均通过原断言，独立Native复用、Candidate实际CPU零回退；本组CPU完整验收14/22，GPU计数不变。限定5749行/字段与两种模板原完整字符串，不外推模型或性能。[验收证据](../support/evidence/a-cpu-data-template-original-20261214.md)。

arange 默认dtype公共修复组件已验：266440.0（qh04，1张RTX4090）87项CUDA回归通过，零跳过/错误/fallback；复用Native265729.0的32项CUDA契约及Mac118项独立CPU回归。源码06e77be发布在独立分支、未合入源码main；16项结构失败在同环境原基线全部重现，整仓门禁未记通过。原GPTQ模型L2/L4与完整节点计数不变，下一项266543仅补Candidate最终状态诊断。[组件证据与发布边界](../support/evidence/a-arange-cuda-component-terminal-266440-20261215.md)。

GPTQ arange修复后266543.0（qh04，1张RTX4090）真实block0重放完成：原整向量SHA严格复现，40个边界与复用Native264143.0逐字节相同；int64索引、实际33份字段/七个标志、前后注册身份和加载ELF SHA已补齐，108原件/13873163字节独立校验。仅诊断，不增加原模型L2/L4或完整节点；下一项266615只补Candidate38层，与Native264168.0对照。[终态审计](../support/evidence/a-gptq-arange-block0-terminal-266543-20261215.md)。

GPTQ全层266615.0（qh13，1张RTX4090）因观察器计数假设失败：两次外部调用在默认auto_graph_replay=1下可产生三次Python捕获。两次整向量均复现，首次38层保存的首差block1仅作线索。CPU最小复现已证明根因；修正观察器保留默认策略，逐份核对所有实际捕获，不改数学或容差，已提交单卡266800补缺。旧失败及未完成的分层保真保留，不增官方L2/L4或完整节点。[失败与修复证据](../support/evidence/a-gptq-full-stages-266615-terminal-20261215.md)。

GPTQ全层266800.0（qh04，1张RTX4090）完整诊断通过：保留默认replay1，两次外部调用对应三次内部捕获；38份首次及76份后续数组逐字节一致，两次旧整向量严格复现，Native264168.0复用。首差为第1号块733/61440个FP16元素、最大差0.001953125；只定位层，不授整模型L2/L4。143原件/19580295字节独立验真。实测分配峰值约9.73GiB，否定旧3GiB估算，后续同类全层入口至少留14GiB可用；无L4授级。保留266615失败和原模型数值失败。[完整实际捕获与资源审计](../support/evidence/a-gptq-all-trace-terminal-266800-20261215.md)。

GPTQ 第 1 层单卡诊断 270496.0 已逐字节复现两端冻结参考。输入 RMSNorm 与 Q/K/V 一致，最早已观测差异为 o_proj 输出的 28 个 FP16 元素，具体算子及官方 L2 待定。 [Evidence](../support/evidence/a-gptq-block1-270496-20261216.md).

<a id="unit-execution-math_template"></a>

#### Math / Qwen3 模板原例

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/test_align/test_template/test_llm.py`。

选定 CPU/主机：0；CUDA L1/L2/L3/L4：3/1/0/0。原始 Jittor/原生批次：[PyTorch a-math15b-original-torch-20261209 · 1/0/0](#execution-a-math15b-original-torch-20261209), [Jittor a-math15b-original-jittor-20261209 · 1/0/0](#execution-a-math15b-original-jittor-20261209), [PyTorch a-qwen3-4b-original-torch-20261210 · 1/0/0](#execution-a-qwen3-4b-original-torch-20261210), [Jittor a-qwen3-4b-original-jittor-20261210 · 1/0/0](#execution-a-qwen3-4b-original-jittor-20261210), [Jittor e-ernie-jittor-original-262373 · 1/0/0](#execution-e-ernie-jittor-original-262373), [PyTorch astra2-codegeex4-native-312408 · 1/0/0](#execution-astra2-codegeex4-native-312408), [Jittor astra2-codegeex4-candidate-312409 · 1/0/0](#execution-astra2-codegeex4-candidate-312409), [PyTorch astra2-gpt-oss-native-313435 · 1/0/0](#execution-astra2-gpt-oss-native-313435)。原始日志仓外留存；源码链接单独不构成执行证据。

仅 `tests/test_align/test_template/test_llm.py::test_qwen2_5_math`：独立 Native 与 Jittor 各在单卡 RTX 4090 通过原始两模板响应断言；相同精确资产、两组 51-token 输入、两组 128-token 输出及响应文本完全吻合，候选回退 0。只授本原例的 L1/L2 输出验收；L3/L4 源码不适用，默认安装未验收。见[完整限定证据](../support/evidence/a-qwen25-math15b-template-20261209.md)。 另 `test_qwen3` 在 Native253416.0/Jittor253434.0 各单卡通过四次生成的原模板相等断言，精确 Qwen3-4B/BF16/回退0；只授 L1，L2 待数值或任务质量核对，措辞差异不直接判数值失败。见 [Qwen3 限定证据](../support/evidence/a-qwen3-4b-template-l1-20261210.md)。

2026-12-11完成YuFeng Guard同分配单卡L4测量255723.0：默认／Jinja延迟比分别0.799／0.795，峰值分配比0.993，10条测量回复与Native一致，回退0。Job和Step保留FAILED1:0，因为测量后的比较器路径类型错误；只修离线比较器并重验留存报告，没有重跑GPU。仅接受此限定L4测量，既有L2失败和整节点未完成保留，不调整公开选定批次或完整节点计数。见[配对实测及首错修复](../support/evidence/a-yufeng-paired-l4-20261211.md)。

<a id="unit-execution-megatron"></a>

#### 教师输出与调度

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/megatron/test_ray_gkd.py`。

选定 CPU/主机：7；CUDA L1/L2/L3/L4：5/5/0/3。原始 Jittor/原生批次：[Jittor ray-gkd-candidate-cpu4 · 4/0/0](#execution-ray-gkd-candidate-cpu4), [Jittor ray-gkd-candidate-scheduler-cpu3 · 3/0/0](#execution-ray-gkd-candidate-scheduler-cpu3), [PyTorch ray-gkd-oracle-assemble-cpu · 1/0/0](#execution-ray-gkd-oracle-assemble-cpu), [PyTorch ray-gkd-oracle-cpu5 · 4/1/0](#execution-ray-gkd-oracle-cpu5), [PyTorch ray-gkd-oracle-scheduler-cpu4 · 3/1/0](#execution-ray-gkd-oracle-scheduler-cpu4); [Jittor ray-gkd-candidate-build-cuda · 1/0/0](#execution-ray-gkd-candidate-build-cuda), [Jittor ray-gkd-candidate-cuda4 · 0/0/0](#execution-ray-gkd-candidate-cuda4), [Jittor ray-gkd-candidate-cuda4-l2 · 4/0/0](#execution-ray-gkd-candidate-cuda4-l2), [Jittor ray-gkd-candidate-cuda4-v2 · 4/0/0](#execution-ray-gkd-candidate-cuda4-v2), [PyTorch ray-gkd-oracle-build-cuda · 1/0/0](#execution-ray-gkd-oracle-build-cuda), [PyTorch ray-gkd-oracle-cuda4 · 4/0/0](#execution-ray-gkd-oracle-cuda4), [PyTorch ray-gkd-oracle-cuda4-l2 · 4/0/0](#execution-ray-gkd-oracle-cuda4-l2)。原始日志仓外留存；源码链接单独不构成执行证据。

`test_build_per_sample_teacher_output_uses_raw_input_length` 的既有 CUDA 原例已复核：独立原生与 Jittor 各通过 1/1，两侧两个输出张量均在 cuda:0，30 个标量完全一致，候选回退为零。原例只断言 raw_len=5、topk=3 的长度/形状和 labels；没有训练、恢复或性能要求，本节点 L3/L4 不适用，不授予性能通过。沿用历史固定 runtime 与私有 CUDA 驻留观察器的限定范围，不外推当前默认安装或分布式训练。见[原件与适用性证据](../support/evidence/a-ray-build-retained-20261208.md)。2026-12-10 重新核验原件后，将本节点补入去重完整验收清单：A 组 CUDA 完整节点 35→36，既有 L1/L2/L4 执行计数不变，无新 GPU 作业。见[补登记证据](../support/evidence/a-ray-build-complete-registration-20261210.md)。 另有四个 `extract_active` 原例的既有 CUDA 阶段完成复核：29 个张量、447 个标量的追踪逐字节一致，前三项保留实际输出；count-mismatch 项仅保留输入，原例 try/except 会接受自身 sentinel 断言，故不据绿测独立证明被测函数确实抛错。三条事前声明形状的限定 L4 比例复核一致，不外推异常路径、训练或整行。见[四节点证据与边界](../support/evidence/a-ray-extract4-retained-20261209.md)。无新运行，聚合计数不变。

用户已恢复CPU-only补测。四条CPU拼接原例复用独立Native190689.43/Jittor190689.49通过证据，16份CPU张量形状、dtype、值完全相同、fallback0；Native同批第五条失败保留。A组CPU完整验收8→12／22，剩余10；GPU43／65不变。[限定验收证据](../support/evidence/a-cpu-collate4-retained-accepted-20261214.md)。

<a id="unit-execution-align"></a>

#### 对齐损失

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/test_align/test_rlhf_loss.py`。

选定 CPU/主机：0；CUDA L1/L2/L3/L4：5/5/0/4。原始 Jittor/原生批次：[Jittor rlhf-loss-candidate · 4/0/0](#execution-rlhf-loss-candidate), [Jittor rlhf-loss-candidate-l2 · 4/0/0](#execution-rlhf-loss-candidate-l2), [PyTorch rlhf-loss-oracle · 4/0/0](#execution-rlhf-loss-oracle), [PyTorch rlhf-loss-oracle-l2 · 4/0/0](#execution-rlhf-loss-oracle-l2), [PyTorch rlhf-loss-oracle-placement · 3/0/0](#execution-rlhf-loss-oracle-placement)。原始日志仓外留存；源码链接单独不构成执行证据。

这四个参数化节点的配套 L4 只覆盖 2×512×32000、float32/bfloat16、mean/sum 的同步前后向：独立 PyTorch 与 Jittor 各进行 20 次预热和 20 次测量；Jittor 延迟为原生的 1.14、1.15、2.39、2.39 倍（上限 3 倍），峰值显存为 0.21、0.21、0.20、0.14 倍（上限 2 倍），无回退。相同冻结输入的逐元素原始梯度复核中，两种精度各 32,768,000 个元素均在预设容差内，掩码、逐 token log 概率和约简输出亦吻合。此前以相消敏感的梯度总和进行比较而失败的记录保留；本次判断基于完整逐元素结果，不将旧比较改记为通过。性能基线与候选运行于不同的同型号 RTX 4090，数值复核则在同卡完成。仅计这四条路径的限定 L4，整行官方单测仍未验收；原始报告仓外留存。

Qwen3-4B分层诊断256229.0（单4090）完成，两端均逐字节复现各自旧logits；embedding一致，首差为第0块（37-token最大差0.015625，相对L2为0.002858）。仅定位边界，未判定算子错误或授予L2；原L1复用，A38及剩余70不变。见[分层首差证据](../support/evidence/a-qwen3-layer-boundary-20261211.md)。

Omni图片原例的Native参考256447.0已通过（1张RTX4090、1passed/0skip），默认/jinja两套问候和图片请求完整执行；保留audio=True、talker及FP32 token2wav，全部参数cuda:0。候选与独立L2未完成，本阶段不增加各等级或完整节点计数。见[Native参考证据](../support/evidence/b-omni-vision-native-reference-20261211.md)。

Qwen3第0块最小复现256434.0（单4090）已通过两端整模型参考门禁，复用Native256380.0；预热状态解释了旧Jittor重放门禁失败，旧失败保留。首个同输入输出差异为K RMSNorm的2／37888个BF16元素，最大差0.03125；FP64事后值与候选一致，仍需核对Native FP32归约／舍入，未授L2。A38及剩余70不变。

Omni 元数据修复已发布，实际处理器及原图预处理通过；256664.1（1张RTX4090）加载全部五分片后因5个thinker参数FP32/BF16不符而停止，尚未推理。原断言与dtype门禁保留，不增加候选L1/L2或完整节点计数。见[前端组件及失败边界](../support/evidence/b-omni-frontend-components-20261212.md)。

Qwen3 K RMSNorm的Native256662.0／Jittor256672.0实际中间值均通过原参考门禁：关键均值与inverse差1FP32ULP，经BF16中点舍入产生2个输出差值，不据此改RMSNorm。Native SiLU256686.0同输入对照另定位预热模块快捷路径的额外舍入，最小公共分派修复正在定向回归；诊断不计L2。见[实际算子证据](../support/evidence/a-qwen3-knorm-internals-20261212.md)。

Omni 构造dtype15项、数学委托放置12项和cat放置13项组件已通过，均单RTX4090、零跳过/回退；257912.4与258313.4原图原例仍因不同设备边界失败，原断言保留，不增官方或完整节点计数。见[组件验收及原例边界](../support/evidence/b-omni-placement-components-20261212.md)。

Omni 258356.4 原图原例 L1 已通过（1张RTX4090、1passed/0skip、零回退），默认/jinja共四个输入与生成序列均逐token匹配Native256447.0。原dtype、audio/talker/token2wav、配置与断言保留，此处记录历史 L1。313090.0 已补齐 L2 并完成该配置验收，默认安装未验证。见[原例L1证据](../support/evidence/b-omni-vision-original-l1-20261212.md)。

12月12日首错定位：cuDNN支持查询RNG副作用已修复并通过4条CUDA回归；无观察器真实训练三次控制仍有梯度重复差异。Qwen3首差缩到SDPA的3个BF16值，Native12次布局控制全复现自身，排除布局单独解释。分类及Qwen3 L2仍未通过；完整42／剩余66不变。见[分阶段证据](../support/evidence/a-operator-localization-20261212.md)。

InternVL3.5-HF 的30项抗锯齿合约/38输出梯度已验收，258711.2原五patch处理器全部输入与Native逐字节一致；258711.3仍失败于原SDK/HF文本断言。组件不计官方通过，等级与完整节点计数不变。见[阶段证据](../support/evidence/b-hf-antialias-stages-20261212.md)。

PIL工厂设备归属已修复：Native258957.2和修后258957.3各12项通过，258957.4原SDK/HF五条输入路径全部逐字节匹配Native；258957.5仍失败于原文本断言。不增加官方或完整节点计数。见[修复与边界](../support/evidence/b-hf-pil-factory-stages-20261212.md)。

Qwen3 原 Native Flash 与 Candidate cuDNN 的 provider 差异已核实；强制 cuDNN 的 Native 全53248值等 Candidate，但原参考不替换。Jittor Flash BF16 桥接 warmup 仍有49017值不同，数值未通过。见[持续首错证据](../support/evidence/a-operator-localization-20261212.md)。

259111.0 已证实 Flash 外部边界布局缺陷：仅连续化输入将49017处差异降到1处，逻辑输入不变。保留1个BF16残差且不授L2，259191.0局部边界回归与冻结重放通过，但后续源码Core门超时；草稿PR6未合Core主分支。

BF16 LayerNorm稳定性修复：259199.1六种核心规格和259199.2两处真实Norm均通过；259199.4整层稳定但仍4元素超原容差，259210.1官方文本断言仍失败。官方计数不增加。见[修复与边界](../support/evidence/b-hf-bf16-layernorm-stages-20261212.md)。

HF原例259309.5的SDK/HF文本相等断言已通过（1GPU、1passed/0skip、零回退），仅增加候选L1。候选重复文本仍不同于Native，数值L2和完整节点未通过。见[一致性L1及边界](../support/evidence/b-hf-original-consistency-l1-20261212.md)。

BF16 LayerNorm算术对齐：259567.1五项公开回归、259567.2真实Norm八次逐位Native、259567.4真实视觉层11原容差均通过。整模型L2/默认安装仍缺，官方计数不变。见[适用阶段及边界](../support/evidence/b-hf-bf16-welford-stages-20261212.md)。

FA2精度阶段：259819.1/.2的9份真实attention输出逐位Native，259895.2固定Native embedding的完整24层编码器逐位Native，259949.2原输入projector原容差通过。原pixels视觉塔仍失败，整模型L2/默认安装仍缺，官方计数不变。[适用阶段及边界](../support/evidence/b-hf-fa2-encoder-projector-stages-20261213.md)。

A146的`tests/test_align/test_template/test_llm.py::test_qwen2_5`原例使用Qwen/Qwen2.5-7B-Instruct-1M。离线核对17个定向缓存路径与小manifest，尚未证实完整精确1M资产；现存普通7B及其revision不能替代。此范围检查不证明服务器全局不存在。原例为seed42、每请求batch1、max_tokens128、temperature0，Swift/Jinja共4请求并断言最终response一致；未显式指定dtype/attention/revision，缺精确config时不宣称已绑定BF16。保留精确revision、全部shard/tokenizer/config SHA资产与setup/runtime/实际显存的恢复条件；不下载大模型、不授GPU通过或官方跳过，也不自行增加原例没有的性能阈值。



CUDA13新核心阶段：260853.0/260866.0准入；260853.3实际Norm4096两次逐位Native，末层Linear两次原.01/.01内通过；260866.1原pixels的patch Conv两次原容差内通过；260874.0新CUDA13 FA2的真实第一层9组输出逐位Native。各用1张RTX4090、零回退；260877.0整塔在原list尺寸Conv构造前置失败，未进入数值；组件不计整模型L2，默认安装与完整节点仍缺，官方计数不变。[适用阶段及边界](../support/evidence/b-hf-native13-components-20261213.md)。

F 组 Qwen2.5-Omni 原音频节点：固定原例 128-token、两次音频请求及 response==response2 不变；独立原生 L1 Step260902.0 与 Jittor L2 Step261041.0 各在一张 RTX4090 上原 JUnit 1 passed，Jittor 峰值分配22,416,923,136 B。私有兼容入口仅将音频池化结果非原地转置；旧失败保留。L3训练和L4性能非原例要求，不计；不外推默认安装。 [双侧证据](../support/evidence/f-omni-audio-original-cuda-20261213.md)。

InternVL3-1B-hf 原节点262271.2仅补限定L1：原pytest1pass/0skip，但SDK/HF回复均为空，Native248972.0非空。Job/Step在pytest后读取私有uuid失败，FAILED保留；fallback0和相同core由错误前第84行断言的控制流证明，不伪造runtime回执，不填写未知FA2总次数。733个原BF16参数值核验通过，不授L2/质量/完整节点或默认安装。见[原例及失败边界](../support/evidence/b-internvl3-hf-original-l1-20261213.md)。

262353.1仅补InternVL3.5视觉组件：436个原BF16参数值核验；封存Native embedding后的24encoder+原model.layernorm后处理两次5,248,000元素含signedzero逐字节Native259411.1。原pixel整塔两次仍有2,562,698超差、max57.375，非整模型L2。实际FA2总96hits、单currentcore、fallback0；默认route和install未认证，无projector/语言/生成，不增加任何等级或完整节点。见[条件阶段与失败边界](../support/evidence/b-hf-encoder24-conditional-stage-20261213.md)。

DC组件原测试262624.0在1张RTX4090上9pass/0skip，含Torch兼容构造及图像边界6项、未激活TorchFacade的原生Jittor LayerNorm2项、BF16/head64 FA2前后向1项，各组fallback0。FA2走当前SRC重新编译后通过；运行ELF／构建metadata尚未保全，缓存重用未认证。不增官方等级或完整节点，不认证默认安装／stock baseline／整个core。见[组件限定证据](../support/evidence/b-dc-missing-components-20261214.md)。

HF3.5原pixels视觉阶段262800.0（单RTX4090）在显式公共benchmark=False、底层-1→0后，完整24encoder＋原model.layernorm两次各10,496,000B BF16逐字节Native259411.1，含signedzero；436原参数值、原五tiles保留，48FA2hits／fallback0。旧默认262353的2,562,698超差／max57.375保留，默认策略仍未修；无projector／语言／生成，不授官方整模型L2或任何计数／默认安装／core发布结论。[限定阶段及策略边界](../support/evidence/b-hf-pixels-vision24-benchmark0-stage-20261214.md)。

公共Conv默认策略阶段262862.0（单RTX4090）：无显式benchmark setter，Torch=False／Native=-1不变，实际Conv策略0。原五tile、436实际BF16参数、完整vision24＋final LayerNorm两次各10,496,000B逐字节Native259411.1，48FA2hits／fallback0。旧默认失败与显式设置器阶段保留；无projector／语言／生成，不授整模型L2、计数、默认安装或core pins提升。[阶段证据](../support/evidence/b-conv-owner-default-vision-stage-20261214.md)。

Meta工厂修复后，HF3.5原完整生成控制262960.0（单RTX4090）匹配Native全文，753实际参数正确、fallback0；完整数值仍缺。HF3观察器控制与数值采集263001.0（单RTX4090）完成：733参数及RoPE32逐位正确，首prefill通过.01/.01，但首次decode的58311/151674 logits超差、maxAbs0.314453125；call44起token输入分叉。完整L2仍失败，无等级／完整node／默认安装提升。[阶段与首差](../support/evidence/b-hf-meta-generation-stage-20261214.md)。

HF3原配置完整L2已通过：263720.0（qh07/单RTX4090）SDK与HF各90次全词表logits及原输入轨迹逐位匹配复用Native263001.0；733参数与RoPE32一致，完整生成/返回控制通过，零回退。仅增一个精确节点L2，旧失败保留，完整node/默认安装不提升。[验收与边界](../support/evidence/b-internvl3-hf-original-l2-20261214.md)。

InternVL3.5-HF原配置完整L2通过：265176.0（qh06/单RTX4090），SDK/HF各87次全词表logits与原输入轨迹匹配Native263935.0，最大差0；753参数、完整生成/返回控制通过，零回退。仅增该node一个L2，核心发布/默认安装仍待完成。[验收与边界](../support/evidence/b-internvl35-hf-original-l2-20261215.md)。

核心发布门禁已通过并合入Jittor cuda分支306c1567（PR11）：最终Torch CPU smoke5325passed/2309skipped、未知跳过0；结构1588passed、CLI定向86passed，复用未受影响的Native阶段及265251.0单4090核心/设备契约。76文件回读一致，compat包重建审计通过。仅完成核心发布阶段，不增加官方等级/完整节点，不认证默认安装，较后FA2/CUB修复仍分开验收。[发布范围及证据](../support/evidence/b-core-foundation-release-gates-20261215.md)。

CUB CCCL3 核心PR12已发布回读：265477.0单4090原类8passed/0skip，最终CPU core及结构/包门禁通过。同Step完整Mini4B私有eager生成与541参数控制通过，但12/12原数值向量仍失败；保留FAILED2:0，不增官方等级/完整节点/默认安装。[组件与发布边界](../support/evidence/b-cub-cccl3-component-release-20261215.md)。

短行CUDA softmax前向及空输入保护已发布core PR14：266468.0（1张4090）原107回归/24空路径通过，44个独立前向输出及84,050,000个原概率逐位一致；Native输入条件化首层16边界一致。整体作业仍FAILED1:0（16个BF16梯度失败），266603.0整模型12向量仍失败；不增官方、完整节点或L4。[组件与失败边界](../support/evidence/b-short-softmax-forward-component-20261215.md)。

BF16 register softmax反向修复已发布core PR15：266828.0（1张4090）COMPLETED0:0，44梯度回归/12长行ILP/44组独立Native比较全通过，21梯度逐位一致，原容差不变。旧失败保留，整模型12向量仍失败；不增官方或完整节点计数。[限定反向验收](../support/evidence/b-softmax-backward-component-20261215.md)。

Mini4B 当前源码默认配置复测268644.0（qh07，1张RTX4090）原函数1P0skip、四次完整生成通过；只补充既有L1。源码为未发布tree56ccac1，非安装commit；完整L2仍待验收，不新增计数。见[复测证据](../support/evidence/b-mini4b-phi3-original-l1-20261210.md)。

FA2 显式 SRC 有限组件已发布至核心 cuda0d92c923：复用两个正式组件节点与268806.0八种forward几何×三阶段，不新增Swift完整节点、L1或默认安装信用。见[有限发布](../support/evidence/b-fa2-bounded-src-publication-20261216.md)。LoRA268833.0仅入口输入前缀一致；268875.0首dropout数值失败，既有L1与未完成数值阶段保持。见[诊断](../support/evidence/b-lora-firstbatch-firstdropout-diagnostic-20261216.md)。

LoRA 269539.0（1张RTX4090）仅首个Dropout原模型前缀通过，复用Native268875.0，七份原始数组逐位一致；优化器更新为零，完整训练与合并导出尚未验收，旧失败保留，不增加完整节点或等级计数。实验核心源待发布。见[前缀证据](../support/evidence/b-lora-firstdropout-prefix-accepted-20261216.md)。

LoRA Native269884.0（单4090）首次更新参考通过独立原值与三轮自身控制：336份梯度及Adam状态齐，实际LR1e-4→5e-5；候选侧尚未执行该阶段，第二步/完整训练与合并导出仍未验收，不增加完整节点或L2/L3/L4。见[参考证据](../support/evidence/b-lora-native-firstupdate-reference-20261216.md)。

NoInit/CPU MT/连续FP32 CUDA Dropout限定源码已由core PR19发布至ece4bfbc079a8f5e2b2c6b0b827ae1625b115234，42文件远端回读、四包验证通过；首Dropout前缀范围不扩大，原smoke失败与定向补缺分别保留。默认依赖仍锁4b92e2e，未授完整节点/L2/L3/L4或默认安装认证。见[源码发布](../support/evidence/b-lora-noinit-mt-dropout-core-published-20261216.md)。

Mini4B 270550.0（单RTX4090）完成原4calls/JUnit1P0skip，只登记实际layout7诊断packet；不同于synthetic270133/layout0。force clone+sync改变fusion，五项同步前均无独立raw记录、数值位均UNKNOWN，仅V/bias当时未驻留，同步后原/clone相等不授plain保真；seed42仅源码绑定，无额外RNGstate。既有L1复用，不增加官方节点/L2/分母或排除根因。见[实际布局与边界](../support/evidence/b-mini4b-actual-layout7-diagnostic-20261216.md)。

<a id="unit-execution-train"></a>

#### 训练、损失与采样

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/train/test_pt.py; tests/train/test_rlsd_reweight.py; tests/train/test_sdar_loss.py; tests/train/test_sft.py; tests/train/test_vllm_importance_sampling_basic.py`。

选定 CPU/主机：0；CUDA L1/L2/L3/L4：34/33/8/8。原始 Jittor/原生批次：[Jittor full-sft-minimal-candidate-v1-official · 1/0/0](#execution-full-sft-minimal-candidate-v1-official), [PyTorch full-sft-minimal-native-v1-junit · 1/0/0](#execution-full-sft-minimal-native-v1-junit), [Jittor importance-candidate · 16/0/0](#execution-importance-candidate), [PyTorch importance-oracle · 16/0/0](#execution-importance-oracle), [Jittor lora-sft-minimal-candidate-v1-official · 1/0/0](#execution-lora-sft-minimal-candidate-v1-official), [PyTorch lora-sft-minimal-native-v1-junit · 1/0/0](#execution-lora-sft-minimal-native-v1-junit), [Jittor pretrain-minimal-candidate-v1-official · 0/1/0](#execution-pretrain-minimal-candidate-v1-official), [Jittor pretrain-minimal-candidate-v2-official · 1/0/0](#execution-pretrain-minimal-candidate-v2-official), [Jittor pretrain-minimal-candidate-v3-official · 1/0/0](#execution-pretrain-minimal-candidate-v3-official), [PyTorch pretrain-minimal-native-junit · 0/1/0](#execution-pretrain-minimal-native-junit), [PyTorch pretrain-minimal-native-v2-junit · 0/1/0](#execution-pretrain-minimal-native-v2-junit), [PyTorch pretrain-minimal-native-v3-junit · 1/0/0](#execution-pretrain-minimal-native-v3-junit), [Jittor rlsd-candidate · 7/0/0](#execution-rlsd-candidate), [Jittor rlsd-candidate-l2 · 7/0/0](#execution-rlsd-candidate-l2), [PyTorch rlsd-oracle · 7/0/0](#execution-rlsd-oracle), [PyTorch rlsd-oracle-l2 · 7/0/0](#execution-rlsd-oracle-l2), [Jittor sdar-candidate · 9/0/0](#execution-sdar-candidate), [Jittor sdar-candidate-l2 · 8/1/0](#execution-sdar-candidate-l2), [Jittor sdar-candidate-l2-v2 · 9/0/0](#execution-sdar-candidate-l2-v2), [PyTorch sdar-oracle · 9/0/0](#execution-sdar-oracle), [PyTorch sdar-oracle-l2 · 9/0/0](#execution-sdar-oracle-l2), [PyTorch sdar-oracle-l2-v2 · 9/0/0](#execution-sdar-oracle-l2-v2), [Jittor a-sdar-two-returns-jittor-cuda-20261210 · 2/0/0](#execution-a-sdar-two-returns-jittor-cuda-20261210), [PyTorch a-sdar-three-returns-torch-cuda-20261210 · 3/0/0](#execution-a-sdar-three-returns-torch-cuda-20261210), [Jittor a-sdar-three-returns-jittor-cuda-20261210 · 3/0/0](#execution-a-sdar-three-returns-jittor-cuda-20261210), [PyTorch a-sdar-beta-modes-returns-torch-cuda-20261210 · 3/0/0](#execution-a-sdar-beta-modes-returns-torch-cuda-20261210), [Jittor a-sdar-beta-modes-returns-jittor-cuda-20261210 · 3/0/0](#execution-a-sdar-beta-modes-returns-jittor-cuda-20261210), [Jittor c-pt-original-matched-l2-258905 · 1/0/0](#execution-c-pt-original-matched-l2-258905), [Jittor c-sft-original-matched-l2-258905 · 1/0/0](#execution-c-sft-original-matched-l2-258905), [PyTorch astra3-pt-mllm-native-20261223 · 1/0/0](#execution-astra3-pt-mllm-native-20261223), [PyTorch astra3-streaming16-reused-train-20261223 · 1/0/0](#execution-astra3-streaming16-reused-train-20261223), [PyTorch astra2-moe-native-312933 · 1/0/0](#execution-astra2-moe-native-312933), [PyTorch astra2-streaming-native-ce128-313664 · 1/0/0](#execution-astra2-streaming-native-ce128-313664)。原始日志仓外留存；源码链接单独不构成执行证据。

`tests/train/test_sdar_loss.py::test_grad_only_through_student` 的配套 L4 仅覆盖 64×2048、float32、token-mean 的同步前后向。相同 RTX 4090 上两组交错次序的独立 PyTorch/Jittor 冻结比较均通过：延迟为原生的 2.70 倍与 2.61 倍（上限 3 倍），峰值显存为 0.64 倍（上限 2 倍）；损失、指标、学生梯度吻合，教师梯度未产生，Jittor 回退为零。先前跨卡比较的 3.07 倍延迟超限仍作为历史失败保留。同卡结果仅计此路径的 L4，不能外推其他 SDAR 路径或整行；原始报告仓外留存。 默认 beta5 与 beta1 的独立同卡比较也已复核，分别满足原定的延迟及显存门槛；精确配置与边界见[两条限定性能证据](../support/evidence/a-sdar-beta5-beta1-20261208.md)。本次补充不调整聚合计数。 16 个 importance sampling 原例的既有 CUDA L1/L2 已逐节点复核：60 个张量、265 个张量标量及 15 个指标标量的值、形状、dtype 和设备均吻合，候选零回退。阈值节点采用单独修复后的记录，旧 bool.sum dtype 失败保留。原文件只测试本地 MockGRPOTrainer/MockAccelerator 与指标函数，不导入生产 vLLM 引擎；本节点集合的 L3/L4 不适用，不授予生产 vLLM、训练或性能支持。见[16 节点限定证据](../support/evidence/a-importance16-retained-20261208.md)。本次不重跑、不调整聚合计数。 RLSD 7 项与 SDAR 9 项的既有原例 L1/L2 已重新核对保存的 CUDA 张量及梯度，共 88 个张量均满足原冻结容差和掩码要求；不重跑已过原例。各项只复用记录中的限定 L4 或有来源的不适用结论；SDAR 大输入 seq-sum 的旧梯度范数失败仍单列，不授予该大输入的完整数值通过。见[16 项原例与配套阶段边界](../support/evidence/a-loss16-retained-20261208.md)，聚合计数不变。

12 月 9 日补充审计：两条分类原例虽完成原始 JUnit、保存和推理，但 checkpoint 证明后段参数更新停滞，完整训练 L3 暂不授予；保留原始执行事实与旧记录，不增加通过计数。见[分类训练更新停滞](../support/evidence/a-cls-training-update-stall-20261209.md)。

后续修复验收：仅 `tests/train/test_cls.py::test_mllm` 在 `251685.0` 完成 62 次真实更新，全部 337 个优化器状态逐步达到 62、checkpoint 50/62 的 337 份适配器全部变化、最后 5 条推理完成，fallback 为 0。复用现有公共单 worker 预取修复，仅授予固定运行条件下的 L1/L3；旧停滞原件和 test_llm 缺项保留，L2/L4 及默认依赖未认证。完整结构门禁仍有 6 项失败。见[修复原例证据](../support/evidence/a-cls-mllm-prefetch-fixed-20261209.md)。

12 月 9 日后续正式验收：分类 `251900.0` 原 pytest 通过，全部 393 个状态逐步到 248，五个 checkpoint 状态匹配、393 份 adapter 变化、20 次 CUDA 推理完成；关闭 test_llm 的完整更新缺陷。两步 LoRA SFT `251923.0` 原例通过，336 个状态逐步到 2、保存状态实际读到 CUDA、336 份 adapter 变化、原 1 条生成完成。两项仅授固定环境中的 L1/L3，L2 和默认依赖不授，耗时/显存不作 L4。旧失败、观察器失败和诊断保留。见[分类完整更新](../support/evidence/a-cls-llm-prefetch-fixed-20261209.md)与[两步 LoRA SFT](../support/evidence/a-lora-sft-minimal-state-20261209.md)。

12 月 10 日补齐两条 SDAR 返回指标：`test_zero_gap_gives_zero_loss` 与 `test_higher_beta_sharpens_gate` 的 3 个实际 loss / 12 个指标与独立 Native 全部吻合（预定 atol=rtol=1e-5，实测最大绝对差 0），输入/设备及原断言通过，候选回退 0。保留 Native 后续预检失败与首次观察器设备守卫失败，不将它们改记为通过。只增加两条完整 CUDA 节点记录，不重复累加既有 L1/张量 L2 等级计数；L3/L4 源码不适用。见[返回指标完整证据](../support/evidence/a-sdar-two-return-metrics-20261210.md)。

同日补充三条 SDAR token-mean/gate/key 原例的实际返回指标：同卡 Native/Jittor253671.0 各3passed，3loss/12metrics 最大绝对差 0，实际冻结输入一致、回退0。既有等级/完整节点计数不变，历史L4只按原来源复用。见[三条返回指标证据](../support/evidence/a-sdar-three-return-metrics-20261210.md)。

同日补充三条 SDAR beta5/beta1 与 beta3 三聚合模式原例的实际返回指标：同卡 Native/Jittor253799.0 各3passed，5loss/20metrics 最大绝对差 0，实际冻结输入一致、回退0。既有等级/完整节点计数不变，历史L4只按原来源复用。见[beta/聚合模式返回证据](../support/evidence/a-sdar-beta-modes-return-metrics-20261210.md)。

2026-12-11按用户要求记录A146执行队列：15项受阻后置仍为未完成，已过阶段直接复用，CPU-only暂停补测；剩余57条逐项核前置后执行。146条含5条收集受阻标识，不改变141个已收集A组节点或既有验收计数。见[仓内队列及恢复条件](../support/evidence/a-deferred-gpu-queue-20261211.md)。 其中5条Megatron导出已实际执行无GPU收集预检，首错为缺少megatron模块，0条收集成功；分母和通过计数保持不变。

12月11日，SDAR β5／β1的同版本限定L4在256106.0（1张4090）完成：原始Swiftff512877/source2661与Core20a，延迟比2.692／2.745、显存比0.644，原loss/指标/梯度摘要比较通过、回退0。旧优化源码L4独立保留；不增加完整节点计数。见[同版本配对证据](../support/evidence/a-sdar-current-paired-l4-20261211.md)。

SDAR seq-sum的完整梯度首错诊断256155.0（1张4090）保存了全部131072个梯度和实际掩码，两端逐字节相同；旧范数断言仍失败，Native CPU可精确重现该后处理float32统计。保持Job FAILED1:0，诊断不增加任何官方等级／完整节点通过；不修改SDAR数学或容差。见[完整梯度首错证据](../support/evidence/a-sdar-full-gradient-first-error-20261211.md)。

完整阶段复核后，仅SDAR默认β5／β1两项登记为记录配置下的完整CUDA原例：复用253799.0的当前原L1/L2及256106.0的同版本L4，原例输入／loss均requires_grad=False，L3源码不适用。A完整CUDA36→38，适用GPU未完成72→70；旧等级计数不重复增加，256155诊断仍不计通过。见[两项完整验收](../support/evidence/a-sdar-beta5-beta1-complete-20261211.md)。

12月12日三条SDAR token-mean／gate／metric-key在256682.0补齐限定L4：同卡单4090，原源码2661/Core20a，延迟比2.3853、显存比0.64354，原数值比较通过／回退0。复用253671.0原L1/L2，L3源码不适用；A38→41、剩余70→67，不重复等级计数。见[完整证据](../support/evidence/a-sdar-three-complete-20261212.md)。

12月12日补充β3聚合节点完整阶段审计：复用原例253799.0与已过seq-mode性能；256155.0保存的131072个真实梯度／掩码逐字节一致，独立解析参考最大差3.59e-10，在原容差内。旧范数断言FAIL和Job FAILED1:0不改记通过；独立全值审计闭合质量缺口，无新GPU或L4。A41→42、剩余67→66。见[阶段证据](../support/evidence/a-sdar-modes-complete-20261212.md)。

A组采集范围更正：已在无GPU最小复现中证明generate包装器丢失签名，使Swift遗漏use_model_defaults=False并将Qwen3原greedy路径改为模型默认采样；相关失败不能归因生产原例回归。已保留全部旧记录，修复签名并核验最终生效模式后再采缺项。Guard256940.0rawforward仍103516个logits超原容差，原L1/L4复用。完整42、剩余66不变。见[实验回执和更正](../support/evidence/a-gpu-unit-runtime-journal-20261212.md)。

修正后实际greedy的257281.0（单4090）通过Native/Jittor原断言与Jittor观察器保真门禁，399参数身份一致；首个13-token prefill仍有87418/151936份logits超诊断界限，最大差0.3125，后续存在前缀分叉。Job保留FAILED21:0，不授L2或新增计数，完整42／剩余66。见[真实模式参考](../support/evidence/a-qwen3-greedy-reference-20261212.md)。

12月12日首错定位：cuDNN支持查询RNG副作用已修复并通过4条CUDA回归；无观察器真实训练三次控制仍有梯度重复差异。Qwen3首差缩到SDPA的3个BF16值，Native12次布局控制全复现自身，排除布局单独解释。分类及Qwen3 L2仍未通过；完整42／剩余66不变。见[分阶段证据](../support/evidence/a-operator-localization-20261212.md)。

A 组后续诊断：Native 冻结 mask 自检995条逐字节一致；真实2×2 CE 在 AMP 下出现前向与梯度差异，公共 FP32 计算保护仍在验证。完整 structure 为1575通过/5失败/4跳过，不授全库认证。完整42、剩余66不变。

259153.0 单4090的 CE 公共计算保护诊断24项全通过，原完整L2仍未通过；259191.0终态TIMEOUT且局部回归已通过。后继566fd88的259392.0通过8条CUDAsoftmax回归、CPU nativeCE1条与TorchCUDA Core231条，最终结构收集因运行器工作目录找不到benchmarks.asv而失败，1573收集/0执行；下一公共CE接口对照Job259475申请1卡、Priority排队，尚无实际Step。Native公开CE AMP实际为窄log-softmax加FP32NLL；公共接口桥接另行待验。源码草稿PR6/7未合Core主分支，完整42／剩余66不变。

259475.0单4090完成96项公开CUDAAMP CE loss/dtype/完整输入梯度/shape对照及3项源码回归，均过且零回退；草稿PR8未合Core主分支。真实393参数首微步259544.0(qh04,1GPU)在途，旧248步L1/L3复用；诊断不计官方L2，完整42/剩余66不变。

<a id="c-training-originals-l2-20261212"></a>

C组PT/SFT原例在258905.3/.4完整L2及全部12次SFT推理通过，各单RTX4090/fallback0。实跑source702与已发布core `bb35b7f56d9d3bbc18c0c55988281c4b8f7b1721` 的release0be经显式AST/源码等价关联，不伪称0beGPU重跑。限定CPU资格为native259526.1、focus259591.1、Torch.2、structure.4、packaging.6；hostcpp.7两失败保留，255417.3只按同header/未变函数复用。原smoke失败/.45取消、KI-TEST-020保留。本次验收登记C35/L2+2，B最新L1=129、原82历史/performance及其他组不变；下游发布以包含本证据的main提交为准，不宣称整框架全绿、默认安装或整库支持。见[证据](../support/evidence/c-training-originals-l2-20261212.md)。

259544.0保留FAILED1:0：真实梯度保真未过(206/393逐字节一致)，同mask参考下模型logits差0.0625；CE同输入原算子已对齐。精确aa853的TorchCUDA Core234通过，structure1575通过/5基线失败/4跳过。下一分类层原配置边界259756.0(qh04,1GPU)运行，Native模型/完整108行GEMM复现。官方42完整/66剩余不变。

259865.0（qh04，1×4090）终态COMPLETED0:0，fallback0。两端严格复现旧模型logits/loss；731份有效参数名称、dtype、shape与字节指纹全部一致。embedding和首个RMSNorm输入/输出一致，首个有效token差异位于decoder第0块输出：105616/135168值不同，最大差0.125；按259756已证pooling规则选取位置53、33。RoPE inv_freq仅第37值差1个F32 ULP（2.91e-11），尚未建立数值因果，未替换buffer。32边界每端约10.6MB，无backward/优化器更新；下一步先要求单块重放复现各自原输出，再定位内部算子。不授官方L2；完整42/剩余66保持不变。 [operator evidence](../support/evidence/a-operator-localization-20261212.md).

259936.0（qh08，1×4090）终态FAILED1:0：Native独立块复现整模型第0块，25个边界约12.2MB且观察器保真；Candidate也复现旧块输出，但第二轮自动GraphReplay warmup/capture重复调用子模块hook，新增观察器唯一调用断言失败，尚无跨端子模块数值结论。259996仅补Candidate，申请1卡、Priority排队、尚无实际Step；Native259936.0直接复用。v2只加与259865原decoder边界一致的根输出hook，不改全局重放设置、生产数学或容差，须再次通过双保真硬门槛。完整42/剩余66不变。

259996.0（qh04，1×4090）补采完成，fallback0；复用Native259936.0，双方独立块及观察版均严格复现各自旧输出。首差在Q投影，有效token50809/135168值不同、max0.5；K为7209/22528、max2，V为12321/22528、max0.03125。此前Norm输入/输出、RoPE cos/sin、mask和位置均逐字节相同。260055.0（qh04，1×4090）三条线性原算子两端严格复现，进一步证明无bias GEMM两端SHA全等；Candidate将该BF16 GEMM结果再加bias，三条又全部SHA等Native默认。Native默认True→False→True恢复后，原默认三SHA重新复现；False也改变无bias GEMM，故不能把策略干预仅解释为bias舍入或外推全部BF16 linear。参考固定Torch git70d99e9、已加载cuBLAS13.1.0，原默认参考/断言/容差不变，无官方L2信用。260107申请1GPU采Native默认BLAS/Lt API日志，最后调度快照为Priority排队、尚无实际Step；不更换provider或改生产数学。完整42/剩余66不变。

260107.0（qh07，1×4090，31秒仅用于调度）完成，默认Q/K/V三SHA严格复现。实际cuBLASLt日志记录1MiB workspace、COMPUTE_32F及BIAS epilogue，算法21的Q选择split-K=2，K/V选择16，均使用OUTPUT_TYPE归约；日志约25KB，不推断物理kernel数。当前Jittor默认记录为split-K=1／无该归约，下一短项只做任务局部单heuristic与workspace/reduction对照，生产源码未改，所有原参考与验收标准保留。另已核ModernBERT6文件及JD资产；其248更新／五checkpoint的压力与双侧原件预算未核定，按大输出后置，旧提交审批边界保留；未证明OOM／不支持，未计官方跳过。完整42／剩余66不变。

260221.0（qh08，1×4090）完成任务局部首heuristic对照：先严格复现三条旧Candidate投影，再在Native已记录的1MiB预算下请求单个vendor heuristic，Q/K/V输出共221184值全部SHA等原Native260055，max差0，两种fallback均0。记录的Q为算法21/split-K2，K/V为21/split-K16，归约值4；各算法所需workspace663552字节。属性查询与偏好设置返回状态未单独记录，保留该证据限制，不把数值对齐外推为所有偏好或运行时一致。原始数组仅884736字节，耗时仅用于调度。公共修复尚待完整梯度与checkpoint重算验收，未授官方L2，完整42／剩余66不变。

260275.0（qh04，1×4090）以FAILED1:0终止：共享候选07b05bb的三条真实Q/K/V投影全部SHA等Native，fallback0；新增CUDA回归3通过、1失败、0跳过，checkpoint重算、后端策略切换及模块热图重捕获已通过。首错在单行输入的bias梯度，64/64值不同、最大差1.125，期望为1；尚未将根因归到原始folded BGRADB、包装层或读回。真实Trainer与后续Core/原生graph-replay门禁均未启动。260328保留原源码，只隔离rows1/32的folded、unfolded和公开F backward；申请1卡，当前Priority排队，尚无实际Step。原失败保留、已过阶段复用，不授官方L2，完整42／剩余66不变。

260328.0（qh04，1×4090）COMPLETED0:0，原源码07b05bb未改。rows1/32的直接folded两遍与unfolded dW/db全部等精确数学参考；公开F backward仅rows1的db错误（max1.125），dx/dW正确，rows32三项均正确。此次显式全设备同步，不足以排除时序或生命周期问题，也不能把缺陷直接归为BGRADB。只读辅助260328.1分配0GPU，实际映射libcublas/Lt.so.12的SHA均匹配已安装12.2.5.6 wheel RECORD；Native13.1是独立环境。已归档823516825字节匹配缓存，仅算资产。260346申请1GPU，只观察真实g布局/dtype、回调返回db与叶子交接；原投影及3项回归不重跑。完整42／剩余66保持，不授官方L2。
 260346.0（qh04，1×4090）COMPLETED0:0，但冷启动公开反向的output/dx/dW复现旧SHA、db正确全1，属于未复现，不是修复。该入口遗漏260328的folded两遍→unfolded一次预热顺序；没有采到回调元数据，旧失败继续保留。260388补回顺序与存活引用，生产07b05bb不改，申请1GPU，当前Resources排队且无实际Step；观察器必须先保持四输出SHA才解释边界。已过投影/三项回归复用，正式完整42／剩余66不变。 260388.0（qh04，1×4090）COMPLETED0:0：恢复原预热顺序后，baseline四输出SHA全部复现260328，含坏db。观察器未保持完整SHA，故不解释其回调返回边界；但安装回调观察器之前的第二组raw folded两次已经错误，unfolded仍正确，排除仅wrapper出错的解释。完整原件132864字节、fallback0，生产源码07b05bb未改。下一步只在任务局部检查原API返回状态与db写入范围；不授官方L2，完整42／剩余66不变。 260421.0（qh04，1×4090）COMPLETED0:0：先严格复现旧baseline四SHA。任务局部哨兵控制中，K=1算法12两次返回成功、dW正确、所有CUDA/API状态0，但64个db值全部保留哨兵，未写入；rows32算法21两次则64值全部正确。指针均256字节对齐。保留额外填充/同步的时序边界；这与NVIDIA CUDA12.3Update1公布修复的K=1 BGRAD缺陷相符，当前Candidate实际库12.2.5.6。最小候选bbaaad5仅使单行db返回原上游梯度reshape、dW沿原unfoldedGEMM，新增非均匀梯度回归；260458申请1GPU，先补失败矩阵、新native回归和5guard，再真实Trainer两arm/196mask及conditioned参考比较。源码尚未GPU验收，不授L2；完整42／剩余66不变。 260458.0（qh04，1×4090）FAILED1:0：原失败Torch完整梯度矩阵通过，新native非均匀梯度回归通过，guard五项中4通过/1失败，无跳过。单行梯度修复已在这两项范围验证；嵌套warm replay的outer首输出为全1（15/16差异、max2），发生在policy变化之前，真实Trainer未启动、196mask未采。448c771只在外层host DAG捕获期间展开inner普通算子，以保留输入依赖；后续replay不全局关闭。260481申请1GPU，先冻结旧call配对，再原失败guard和新增变化输入测试，随后原Trainer两arm/196mask及conditioned比较；六个已过源码节点复用。完整42／剩余66不变，完整轨迹L2和独立分类L4继续单列。 260481.0（qh04，1×4090）FAILED1:0，新增采集器在torch存在性检查就停止，配对臂0、源码测试0、真实Trainer未启动；这不是数值失败。显式runtimeRoot可发布独立Torch命名空间，即使SHIM=0，不能据presence或owner单独断言jt原生入口被替换。v2保留原启动环境，核实际jt.Module/nn.Module/GraphReplay身份并记录Torch来源和owner，旧错复现与新路径精确门不变。260509申请1GPU继续，448源码未变；已过六项复用，完整42／剩余66不变。 260509.0（qh04，1×4090）已终态FAILED1:0：旧/新嵌套依赖配对通过，原失败guard与新增输入依赖测试2通过、0跳过，连同复用六项共八项定向源码节点通过；Core/Smoke全套尚未完成。真实Trainer两臂各393梯度，196前向及196重算mask全部采齐并与Native条件输入一致，但只有212份梯度字节相同、181份不同，观察器完整保真失败。260558.0（qh10，1×4090）COMPLETED0:0仅表示递进诊断完成：尚未安装mask观察器的两次基线已有183/393份LoRA_B梯度不一致，前向/loss/输入/RNG一致，因此没有继续空profile或mask保留臂，不能将差异直接归因于观察器。两基线仍共用原forward hook，并非完全无观察执行。无正式L2或L4新增，完整42／剩余66不变。下一260623.0已在qh04、1×4090运行：复用真实投影/RoPE/mask重建attention，先核旧前向，再对固定非随机合成dOut做八次完整backward重复；缺真实dOut，不冒称训练backward复现。 260623.0（qh04，1×4090）COMPLETED0:0：冻结投影沿原RoPE和真实mask重建后，attention前向SHA严格复现259996.0旧边界。重建provenance及另行物化两种构造实际layout均为0，各八次完整dQ/dK/dV逐字节相同，50份原件共16588800字节逐SHA核验，RNG未变、fallback0。dOut为固定非随机合成输入，因此仅证明此输入/布局/上游梯度下的内核自身重复性，不证明整模型或原训练backward。未启用deterministic选项、未改生产数学；实际loaded maps确认cuDNN库位置，安装版本frontend1.32.1/cuDNN9.27.0.42。下一260639.0（qh04，1×4090）检查三组原LoRA参数及原2×54×1536输入：直接/checkpoint、dropout关闭/0.05各八次，使用合成上游梯度、无mask观察器、不作优化器更新。正式完整42／剩余66不变。 260639.0与260661.0（均qh04，1×4090）已COMPLETED0:0：原首层三组LoRA参数和2×54×1536输入，以固定合成上游梯度分别检查三输出与单concat输出；直接/checkpoint、dropout0/0.05四组各八次，全部完整B梯度逐字节一致，A/输入梯度均为零，各96份原件/2MiB逐SHA核验。单输出复用同Candidate CUDA seed/offset，无dropout梯度严格等三输出参考；两协议均未复现整模型的183份差异。它们不是原训练backward或完整观察器保真，未改生产数学/dropout/容差、不授官方L2。分类保留失败及恢复条件：需要真实上游dOut或保留整模型依赖后继续；先切资产齐备的Nemotron。 260806.0（1×RTX4090）已COMPLETED0:0，补齐tests/train/test_train_eval.py::test_train_eval_loop独立Native侧L1/L3：原batch5、20updates、checkpoint5/10/15/20全部保留；四次真实GSM8K各10样本，指标0.1/0.2/0.3/0.4，没有被吞掉的EvalScope错误，JUnit1/1零跳过。最小兼容修复只在私有PYTHONPATH使用EvalScope1.0.2及ANTLR4.9.3，Native Torch2.11.0+cu130/Transformers4.48.3与原断言不变；旧252273评估失败保留。约4GiB检查点在节点scratch完成保存、SHA和CUDA optimizer存储元数据核验，持久保留458345字节必要证据。Native单侧通过不等于Jittor或整项通过；L2/L4继续开放，耗时与采样显存只供调度。完整42／剩余66不变。 tests/train/test_train_eval.py::test_train_eval_loop现已补齐两侧原例L1/L3：Native260806.0与Jittor260840.0均为实际1×RTX4090、COMPLETED0:0、JUnit1/1零跳过，原batch5/100样本/20updates/checkpoint5、10、15、20及四次各10样本GSM8K评估不变。Jittor676参数和1缓冲均CUDA，20微批最大编码长度366，最终fallback0，记录loss/grad_norm均有限且梯度范数非零。Jittor四次评估0.3/0.3/0.4/0.3，Native0.1/0.2/0.3/0.4；两条独立训练轨迹未受控对齐，不授L2。L4适用性/契约仍待核，冷启动耗时及采样显存不计性能通过。兼容修复仅私有EvalScope1.0.2/ANTLR4.9.3；真实Jittor优化器保存为portable pickle而非NativeZIP，后置归档器已在两种真实旧检查点验证后补格式识别，仅解析opcode、不反序列化执行，不改在途原测试或数学，旧版/新SHA及修订回执均保留。Jittor实际5.659GB检查点位于节点scratch，必要证据464849字节。源码功能分支support-unit-a-bf16-linear-vendor-20261213已推送并回读4b2498c，供复查；Smoke、PR与源码main合入尚未完成。完整42／剩余66保持不变。

ModernBERT264355.0在qh06单4090完成冷编和真实writer预检，原测试收集前因公共Flash包缺少layers模块FAILED3:0；Native263929实际SDPA。物理缓存归档含旧scratchRPATH，不作可迁移命中证明。无新通过。[首错与恢复条件](../support/evidence/a-modernbert-original-terminal-264355-20261215.md)。

Embedding0.6B 的 Native Flash ABI 前置已补齐：匹配 Torch2.11/cu130 的私有社区 wheel 已完整验SHA/RECORD，85个Python文件与固定上游相同，ELF及隔离真实Native导入通过且未初始化CUDA；完整SFT入口与精确资产绑定也已核验。Job267216仅申请1卡，记录时仍排队、无实际Step；完整原例及22份checkpoint尚未执行，不授任何官方阶段、不改43/65计数。见[依赖与执行边界](../support/evidence/a-embedding-native-flash-readiness-20261215.md)。

Embedding Native原例267216.0已在qh04单4090完整通过437微步/110更新及22份checkpoint读回，392个优化器计数每次保存均匹配global_step，实际BF16Flash前后向已核验，独立审计与传输SHA均通过。仅Native侧L1/L3，Jittor完整原例及L2/L4仍缺；326秒与峰值allocated约1.293GiB仅供排程，43/65计数不变。见[Native完整训练证据](../support/evidence/a-embedding-native-original-267216-20261216.md)。

Embedding候选268858.0/268911.0均在预检失败、未进入原训练；已定位旧私有C9缺少真实GQA反向所需sum_out，改复用干净公开cuda9896a644。269015.0在qh17/单4090运行的快照不计通过；Native267216.0继续复用，43/65不变。见[失败与恢复原件](../support/evidence/a-embedding-candidate-original-recovery-20261216.md)。

Embedding原例269015.0现已在qh17/单4090通过Jittor L1/L3：437微步、110更新、22份完整保存读回，392个优化器计数在各保存步完全达到原global_step；392份FP32 adapter每份均变化，真实BF16Flash前后向、fallback0和独立终态/运输SHA核验通过。复用Native267216.0；L2/L4仍未授，43/65不变。公开cuda9896a644修复已复用，旧失败保留；冷耗时与allocator峰值仅排程。见[原例验收](../support/evidence/a-embedding-candidate-original-269015-20261216.md)。

ModernBERT 原例 269473.0 在单张 4090 上通过 Jittor L1/L3。完整执行 990 微步、248 次 Trainer 更新、5 份保存读回及 20 条 CUDA 推理，复用 Native263929.0。L2/L4 待验收。 [Evidence](../support/evidence/a-modernbert-original-269473-20261216.md).

<a id="unit-execution-utils"></a>

#### 工具计算

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/utils/test_assemble_teacher_topk_logprobs.py; tests/utils/test_max_reserved_memory.py; tests/utils/test_multi_teacher.py; tests/utils/test_teacher_advantage.py; tests/utils/test_torch_utils.py`。

选定 CPU/主机：8；CUDA L1/L2/L3/L4：14/9/0/5。原始 Jittor/原生批次：[Jittor cpu-logic-candidate · 6/0/0](#execution-cpu-logic-candidate), [PyTorch cpu-logic-oracle · 6/0/0](#execution-cpu-logic-oracle), [Jittor ray-gkd-candidate-topk-cpu4 · 4/0/0](#execution-ray-gkd-candidate-topk-cpu4), [PyTorch ray-gkd-oracle-topk-cpu4 · 4/0/0](#execution-ray-gkd-oracle-topk-cpu4), [Jittor c-find-sub-module-no-build-failure · 0/0/0](#execution-c-find-sub-module-no-build-failure), [PyTorch c-find-sub-module-native-cpu · 1/0/0](#execution-c-find-sub-module-native-cpu), [Jittor c-find-sub-module-jittor-cpu · 1/0/0](#execution-c-find-sub-module-jittor-cpu); [Jittor multi-teacher-candidate · 3/0/0](#execution-multi-teacher-candidate), [Jittor multi-teacher-candidate-l2 · 3/0/0](#execution-multi-teacher-candidate-l2), [PyTorch multi-teacher-oracle · 3/0/0](#execution-multi-teacher-oracle), [PyTorch multi-teacher-oracle-l2 · 3/0/0](#execution-multi-teacher-oracle-l2), [Jittor teacher-advantage-candidate · 2/0/0](#execution-teacher-advantage-candidate), [PyTorch teacher-advantage-oracle · 2/0/0](#execution-teacher-advantage-oracle), [PyTorch teacher-advantage-oracle-l2 · 2/0/0](#execution-teacher-advantage-oracle-l2), [PyTorch c-topk4-torch-cuda-20261208 · 4/0/0](#execution-c-topk4-torch-cuda-20261208), [Jittor c-topk4-jittor-cuda-20261208 · 4/0/0](#execution-c-topk4-jittor-cuda-20261208), [PyTorch c-streaming4-native-nccl2-261025 · 4/0/0](#execution-c-streaming4-native-nccl2-261025), [Jittor c-streaming4-candidate-nccl2-262370 · 4/0/0](#execution-c-streaming4-candidate-nccl2-262370)。原始日志仓外留存；源码链接单独不构成执行证据。

这四个原例分别为 `TestPacked::test_single_sample`、`TestPacked::test_two_samples`、`TestNonPacked::test_no_offset`、`TestNonPacked::test_with_offsets`（均属于 `tests/utils/test_assemble_teacher_topk_logprobs.py`，固定测试源码 SHA-256 `d3bbc1696aef7a8eff5bf87f83c1b45cd778b55e29e3c26957874c9fc84664ba`）。每项显式传入 `torch.device('cpu')`，仅断言至多两条样本、序列长度至多 9 的合成 top-k 值、索引和填充；原生 PyTorch 与 Jittor（[CPU 历史 Step 证据](../support/evidence/c-topk4-cpu-reference-20261208.json)） 的四项官方原例均通过，独立 CPU 对照涵盖 8 个输出张量、106 个标量及 `-Inf` mask。按[测试规则](testing.md#cuda-acceptance-v2)中同步真实规模速度、峰值内存和阈值的 L4 性能口径，四项**逐项 L4 不适用**，原例没有性能要求或性能主张；这不是性能测试通过，也不增加 CUDA 计数。两批作业虽各分配一张 GPU，原测试实际设备仍为 CPU。原始报告 SHA-256：PyTorch `dff6cc735ea9880de6b06e3be0bb51c00ef93bf494c8ab02f2828c3bbbb7707c`，Jittor `24eb0f0c616cdc7c4e3aca983bc5f6a428354c7b9618d4267871613414efa1dc`；源码/口径逐项审计仓外留存。

<a id="c-host63-reaudit-20261213"></a>

C组原host63逐项审查现为59项原node无GPU阶段、4项真实GPU条件分支已验。59项不代表API/库硬件CPU-only，也不以默认CPU排除GPU。Native261025.1复用，candidate262370.1（两张独立4090）原四例每rank4/4、40次原barrier通过；candidate实际CUDAint32[1]标记归约后为[1]、零fallback、精确NO_BUILD缓存。旧CPU63通过及全部失败原件保留，R7-R10失败不改记通过。限定JT_MPI=0、Slurm allow-task-sharing、私有cwd/project-root及原find_spec(vllm)=None；此前home扫描误纳外部jittor_vllm.egg-info所致可选依赖污染以任务目录边界修正，无core源码变更。Socket路径禁P2P/IB/SHM，不声称默认SHM、默认安装或整库支持。仅4原ID从C.host移至CUDA，C59/39；unique仍214，L1 140→144，L2/L3/L4不新增，执行86→88（两批各4unique，不将2rank8calls计8unique）。此前pending为dated历史，当前四GPU缺项已验；下游发布以包含本证据的main提交为准。见[63项审查](../support/evidence/c-host63-reaudit-20261213.md)、[中文简表](../support/evidence/c-host63-reaudit-20261213.checklist.zh.md)与[真实GPU证据](../support/evidence/c-streaming4-nccl2-262370.md)。

<a id="unit-execution-tuners"></a>

#### 适配器前向

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/tuners/test_swift_base.py`。

选定 CPU/主机：0；CUDA L1/L2/L3/L4：20/20/0/0。原始 Jittor/原生批次：[PyTorch c-swift-forward4-shared-init-torch-cuda-20261208 · 4/0/0](#execution-c-swift-forward4-shared-init-torch-cuda-20261208), [Jittor c-swift-forward4-shared-init-jittor-cuda-20261208 · 4/0/0](#execution-c-swift-forward4-shared-init-jittor-cuda-20261208)。原始日志仓外留存；源码链接单独不构成执行证据。

<a id="unit-execution-cls_alignment"></a>

#### 分类训练对齐

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/test_align/test_cls.py`。

选定 CPU/主机：0；CUDA L1/L2/L3/L4：1/0/1/0。原始 Jittor/原生批次：[PyTorch b-cls-align-native-original-20261211 · 1/0/0](#execution-b-cls-align-native-original-20261211), [Jittor b-cls-align-jittor-original-20261211 · 1/0/0](#execution-b-cls-align-jittor-original-20261211)。原始日志仓外留存；源码链接单独不构成执行证据。

原例完整L1复用254195.2/253452.0；第四配置255394.2只补缺失保存阶段及其两组200条推理。四配置共448更新、2,316项保存状态观察核对；仅原训练/保存/checkpoint推理范围L3通过。一个BF16 bias尾段位模式未变单列，不授L2、续训、RNG恢复、Torch互操作或默认安装；完整节点计数不变。首配置指定 cuDNN 后，首批 290 处前向观测及四批损失一致，累积梯度仍有差异。见[完整证据](../support/evidence/b-cls-alignment-original-l1-20261211.md)。294254.0 回放末层输入，开关梯度时归一化和 Q、K、V 投影均逐值一致，整批梯度仍待核验。294478.0 首微批与指定 cuDNN 注意力的原生对照相比，29 处观测逐值一致，337 组梯度均在容差内。默认原生路径仍有差异。294627.0 接续至首次更新，四批损失均与 cuDNN 对照一致，累积梯度仍有 4 个值超差、320 个零值位置不一致。

<a id="unit-execution-c-host11"></a>

#### C 组主机工具原例（11 节点）

固定上游 Swift [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 的以下未修改原例，独立原生 PyTorch（Step `230314.0`，11/0/0，JUnit SHA-256 `16a5113c0fbe782e001efff113b6c588ac7ffdd3c7a44958dbbbc1ff6fa37b72`）与 Jittor（Step `230364.0`，11/0/0，官方 JSON SHA-256 `d7dac20112666bf16bd51dbcd93da0793fe53f8fa703d8390cbf6ccd31d50112`）均通过。Jittor 的 setup、call、teardown 逐节点全通过。测试设备记录为 CPU，父进程 fallback 0→0。两次 Slurm Step 虽各分配一张 GPU，但此处仅计 CPU/主机原例证据，不增加 CUDA L1–L4 通过数。原断言不涉及数值 L2、训练/恢复 L3 或现实 CUDA 性能 L4；原始日志仓外留存。

- [`tests/utils/test_async_rewards.py::TestAsyncRewardFunctions::test_async_orm_base_class`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_async_rewards.py)
- [`tests/utils/test_async_rewards.py::TestAsyncRewardFunctions::test_async_reward_is_detected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_async_rewards.py)
- [`tests/utils/test_async_rewards.py::TestAsyncRewardFunctions::test_run_async_function_in_daemon_loop`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_async_rewards.py)
- [`tests/utils/test_async_rewards.py::TestAsyncRewardFunctions::test_start_and_shutdown_event_loop_in_daemon`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_async_rewards.py)
- [`tests/utils/test_async_rewards.py::TestAsyncRewardPerformance::test_async_reward_function_batch_performance`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_async_rewards.py)
- [`tests/utils/test_async_rewards.py::TestAsyncRewardPerformance::test_parallel_async_execution`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_async_rewards.py)
- [`tests/utils/test_file_utils.py::TestFileUtils::test_copy_files`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_file_utils.py)
- [`tests/utils/test_hub_utils.py::TestHubUtils::test_download_file_closes_response`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_hub_utils.py)
- [`tests/utils/test_hub_utils.py::TestHubUtils::test_download_ms_file_preserves_bytes_and_closes_response`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_hub_utils.py)
- [`tests/utils/test_io_utils.py::TestIOUtils::test_jsonl`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_io_utils.py)
- [`tests/utils/test_io_utils.py::TestIOUtils::test_jsonl2`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_io_utils.py)

<a id="unit-execution-c-rewards24"></a>

#### C 组奖励工具原例（24 节点）

固定上游 Swift [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 的以下未修改原例，独立原生 PyTorch（Step `229924.0`，24/0/0，JUnit SHA-256 `e7653d4786c27df345b9177600cfa87406da95755411399bbb2bade0b7a5c182`）与 Jittor（Step `229939.0`，24/0/0，官方 JSON SHA-256 `bf79157b6dc8bdbafd034966d297b6b2f0833646e2cd2fb8b4bc0234e85407e6`）均通过。Jittor 的 setup、call、teardown 逐节点全通过。测试设备为 CPU，父进程 fallback 0→0。两次 Slurm Step 虽各分配一张 GPU，但原断言只覆盖主机行为，不增加 CUDA L1–L4 通过数。数值 CUDA L2、训练/恢复 L3 与现实 CUDA 性能 L4 不适用于此原例；原始日志仓外留存。

- [`tests/utils/test_rewards.py::TestMathAccuracy::test_pure_latex_format`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_latex_in_long_text`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_multiple_steps_with_boxed`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_wrong_answer_no_tag`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_batch_processing_no_tag`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_answer_tag_with_plain_number`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_answer_tag_with_latex`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_long_text_with_answer_tag`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_answer_tag_with_complex_expression`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_solution_with_answer_tag`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_answer_tag_wrong_answer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_mixed_batch_with_and_without_tags`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_empty_solution`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_malformed_latex`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_answer_tag_with_extra_whitespace`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_multiple_answer_tags`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_real_world_example_from_user`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_equivalent_fractions`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_different_forms_same_answer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_latex_inline_math_delimiters`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_latex_display_math_delimiters`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_mixed_latex_delimiters`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathORM::test_different_values_are_rejected_when_parsing_fails`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathORM::test_identical_cleaned_values_are_accepted_when_parsing_fails`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)

<a id="unit-execution-c-teacher24"></a>

#### C 组多教师主机原例（24 节点）

固定上游 Swift [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 下，独立原生 PyTorch Step `230249.0` 的 24/24 未修改原例通过（JUnit SHA-256 `c2385beaaeaae3e1c0daaafe3fa5fd34a29429605ea6afe4c08cdb9e2b2f343a`）。Jittor 核心 `507742d6` 的 Step `230253.0` 为 20/24 通过、四个流式调用失败（官方 JSON SHA-256 `764c9b6318976a42530ecb5c3c79f83135ca29abc610304f4de8e9db081d8660`）；固定修复源码 `94c30181` 的 Step `230401.0` 中，四个未修改流式原例均通过（4/0/0，官方 JSON SHA-256 `b5a21c3fe12b5471d15f05719e6d5d5a39d9f4c47a7cebfa47f4c65ecc09d723`）。原四项失败仍保留；结论仅适用于对应源码，不外推其他默认核心。通过项的测试驻留为 CPU、父进程 fallback 0→0，setup/call/teardown 全通过。Slurm Step 分配 GPU 不构成 CUDA 通过；数值 CUDA L2、训练/恢复 L3、现实 CUDA 性能 L4 均不属于这些主机原例范围。

- [`tests/utils/test_multi_teacher.py::TestParseTeacherModelServer::test_parse_empty_json_list`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestParseTeacherModelServer::test_parse_invalid_tags`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestParseTeacherModelServer::test_parse_missing_url`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestParseTeacherModelServer::test_parse_multi_empty_tags_rejected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestParseTeacherModelServer::test_parse_multi_json`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestParseTeacherModelServer::test_parse_non_dict_entry_rejected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestParseTeacherModelServer::test_parse_none`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestParseTeacherModelServer::test_parse_overlapping_tags_rejected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestParseTeacherModelServer::test_parse_single_url`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestParseTeacherModelServer::test_parse_tags_coerced_to_str`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestRouteSamplesToTeachers::test_get_tag_no_tag_returns_none`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestRouteSamplesToTeachers::test_get_tag_reads_tag_key`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestRouteSamplesToTeachers::test_route_one_to_one`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestRouteSamplesToTeachers::test_route_single_teacher_all_samples`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestRouteSamplesToTeachers::test_route_unmatched_fails_fast`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestFetchTeacherParsedByRouting::test_empty_subset_teacher_still_visited`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestFetchTeacherParsedByRouting::test_multi_teacher_scatter_back`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestFetchTeacherParsedByRouting::test_phase_split_concurrent_scatter`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestFetchTeacherParsedByRouting::test_phase_split_non_main_no_infer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestFetchTeacherParsedByRouting::test_single_teacher_one_fetch`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_fetch_by_routing`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_injected_tags_route_correctly`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_interleave_preserves_per_dataset_tags`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_routing_matches_non_streaming`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)

<a id="unit-execution-c-split1"></a>

#### C 组字符串切分主机原例（1 节点）

未修改的 [`tests/utils/test_split_str_parts_by.py::test_split_str_parts_by`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_split_str_parts_by.py) 在原生 PyTorch Step `229835.0`（JUnit SHA-256 `6fb97d7984e364a458f93aef91b80e8b05c6a0126cdf5eb72ed15b181944b5f7`）及 Jittor CPU Step `229915.0`（官方 JSON SHA-256 `b9b17d28d6c422da356304589a24579c8fabbb94984d164b0623a7008782f473`）均通过，Jittor setup/call/teardown 也全通过。此处仅为主机证据，不增加 CUDA L1–L4 通过数。

<a id="unit-execution-c-tuner-host5"></a>

#### C 组 PEFT 与适配器主机原例（5 节点）

固定上游 Swift [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 的以下未修改原例，每项均有独立原生 PyTorch JUnit 与 Jittor 官方运行通过，且 Jittor setup/call/teardown 全通过。候选测试设备为 CPU，父进程 fallback 0→0。Jittor Step `230417.0` 批次因 `test_save_to_peft_mix` 失败而整体失败，其中 `test_save_to_peft_param` 单节点通过；前者在固定核心 `2656f495` 的 Step `230544.0` 单独通过。旧失败继续保留。这些按源码限定的主机结果不增加 CUDA L1–L4 通过数。原例的保存/重载断言仅为有限状态检查，不代表优化器轨迹或恢复验收；原始日志仓外留存。

| 未修改原例节点 | 原生 Step / JUnit SHA-256 | Jittor Step / 官方 JSON SHA-256 |
|---|---|---|
| [`tests/tuners/test_peft.py::TestPeft::test_lora_reload_by_peft`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_peft.py) | `230770.0` / `f047f8c3bc0ce3f3adea204131a7574331687b8464b312679e7fdc37af9737f5` | `232176.0` / `ba042cc572e58671aa5eb458b390f0582d4bb8d18ea608f68c7e891b9a64fae3` |
| [`tests/tuners/test_swift_base.py::TestSwift::test_save_to_peft_mix`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py) | `230408.0` / `20f3f91c00505b8d6dcc2d88557112950de2da0db931d0335407c856db6457d3` | `230544.0` / `7d5a028e2566ba7b56432f95eb68032dba986b1e948d66384342d5f9c3c26bba` |
| [`tests/tuners/test_swift_base.py::TestSwift::test_save_to_peft_ok`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py) | `230601.0` / `f87f54dc42b217ff38ffe9aa884ac5477217d772091142f76ecac325d43ce450` | `230632.0` / `67e4ef3198fa2dc74d922a49de7675590352e9d53205f9b489d4aa2972abad63` |
| [`tests/tuners/test_swift_base.py::TestSwift::test_save_to_peft_param`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py) | `230408.0` / `20f3f91c00505b8d6dcc2d88557112950de2da0db931d0335407c856db6457d3` | `230417.0` / `6bb0203163bd50044e6883477b187184fa4afe736ab3a067726ef703dbd565c5` |
| [`tests/tuners/test_swift_base.py::TestSwift::test_swift_multiple_adapters`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py) | `230640.0` / `11166ec21190315714213e6ce38651bedc3ab914c330e63715968151755ffd62` | `232139.0` / `6d500872946b33a20ea29b0c478d0e3bef8bfa8b7594b73023a971009265d195` |

<a id="unit-execution-c-tuner-host3-20261205"></a>

#### C 组 PEFT 与适配器 CPU 范围原例（新增 3 节点）

固定 Swift [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 的三个未修改官方原例，各自 PyTorch CPU 官方 JSON 精确收集 1 节点且 setup/call/teardown 全通过；Jittor 官方 JSON 同样精确收集 1 节点、三阶段全通过，数值 Slurm Step 均为 `COMPLETED 0:0`。Jittor 作业各分配 1 张 RTX 4090，但模型加载及 Swift.prepare_model 前后所有已枚举命名参数均报告逻辑 `cpu`；分配 GPU 和父进程 CUDA 探针不作为测试张量 CUDA 驻留证据。本表只登记原断言的 CPU 范围结果，不增加 CUDA L1–L4 计数。原始日志和资产验签记录仓外留存。

| 未修改原例节点 | 原生 PyTorch CPU 官方 JSON SHA-256 | Jittor Step / 官方 JSON SHA-256 |
|---|---|---|
| [`tests/tuners/test_extra_state_dict.py::TestExtraStateDict::test_swift_modules_to_save`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_extra_state_dict.py) | `4a165b964787125f5ffb4eba71f3ac29cdb5433f189e66307f4e878924f34756` | `239567.1` / `fba5ea5ed380cececb245ac672e848459ee33100859fe4b83a3cb109056411c8` |
| [`tests/tuners/test_swift_base.py::TestSwift::test_swift_lora_forward`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py) | `f1091de68b4e8e44ee6683e6756944c0ca1bf9c68b41b9ed19ec0a921f5d8593` | `239578.1` / `05c4bbac42889258c286045ac8837fa467682ad5b06f02907ee2b95933421447` |
| [`tests/tuners/test_swift_base.py::TestSwift::test_swift_adapter_forward`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py) | `693e365f441ac3fceaa00b5275648acdf7f1eab748b1a5ab9f6d8a6f98cb4933` | `239587.1` / `3dd243a7261e70c3565fa934fe29780b9baf0dd6ea004ceb1ac497c17fbeeac0` |


等级边界：`test_swift_modules_to_save` 的原断言还检查 `lora2` 选择、分类器状态保存及修改为常数 2.0 后重载一致；另两项只检查同一后端内的基线/停用/启用 logits 关系。两侧原断言已通过，但未留存同输入、同 seed 的独立跨框架原始权重或 logits 数组，故不声明通用数值 L2 对齐。三项都没有优化器轨迹；前者的保存/重载状态断言已覆盖，训练轨迹 L3 不适用，后两项 L3 不适用。它们没有真实性能规模、阈值或性能主张，L4 不适用；这些结论不改变上表的 CPU 范围结果或 CUDA 计数。

<a id="unit-execution-c-bounded-peft-state-20261205"></a>

#### C 组 PEFT 与状态字典原断言的设备待核项（2 节点）

固定 Swift [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 的以下未修改官方原例，原生 PyTorch CPU 与 Jittor 各精确收集 1 节点，setup/call/teardown 均通过；Jittor 数值 Step 为 `COMPLETED 0:0`。Jittor 作业虽各分配 1 张 RTX 4090，但现有报告只有父进程 CUDA 探针与零回退，不能证明测试工作进程的模型权重、适配器参数或比较张量驻留。这里仅登记双方原断言通过，**不计入 CPU/host 99 个已选节点或 CUDA L1 51 个已选节点**，也不据此声明跨框架 L2、训练 L3 或性能 L4 通过。原始 JSON/JUnit、设备更正及先前失败记录仓外保留。

| 未修改原例节点 | 原生 PyTorch CPU 原件 | Jittor 数值 Step / 官方 JSON SHA-256 | 设备证据缺口 |
|---|---|---|---|
| [`tests/tuners/test_peft.py::TestPeft::test_peft_lora_dtype`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_peft.py) | Step `230804.0`，原始 JUnit SHA-256 `a95f01563cf34364f1fcffeecb92f10f70e213e6db1f5072c31a4831e11caac0` | `237936.0` / `8c29b7d78def8d797a6906e4c3b4317211ae669350f111092c5cf52feee8d905` | 未直接记录 Jittor 工作进程的参数和张量设备 |
| [`tests/tuners/test_extra_state_dict.py::TestExtraStateDict::test_swift_extra_state_dict`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_extra_state_dict.py) | 官方 JSON SHA-256 `1cbf6231047330683d7d637434e156f5a982ed00056846a6645371596252ba84`，实际 0 GPU | `238180.0` / `8c29f08127e8f566fad26c5f8dc4f7b0f7b34c99089d032b2d6ead87b9934312` | 冻结 StructBERT trace 只采首个模型参数为逻辑 `cpu`，不覆盖全部参数或中间张量 |

<a id="unit-execution-c-skips5"></a>

#### C 组官方源码跳过项（5 节点）

固定上游 Swift [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 为以下五个已收集原例标注 `@unittest.skip`；按官方 pytest 语义不执行测试体。它们保持源码可证的跳过状态，不计 CPU 或 CUDA L1–L4 通过。下列 SHA-256 已对照冻结上游源码核验；未移除装饰器，也未另行执行跳过的测试体。

- [`tests/tuners/test_peft.py::TestPeft::test_lora_merge`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_peft.py): `@unittest.skip`; source SHA-256 `6a0d15056e354842027cdf617f125eced7772b645416d2032dec3f987e0d75f4`.
- [`tests/tuners/test_scetuning.py::TestSCETuning::test_scetuning_on_diffusers_v1`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_scetuning.py): `@unittest.skip('Legacy test cases')`; source SHA-256 `e98c3cbda24aee9a63b1250b3baa727f596aae518e7e7a550d1aac3a7e75be0a`.
- [`tests/tuners/test_scetuning.py::TestSCETuning::test_scetuning_on_diffusers_v2`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_scetuning.py): `@unittest.skip('Legacy test cases')`; source SHA-256 `e98c3cbda24aee9a63b1250b3baa727f596aae518e7e7a550d1aac3a7e75be0a`.
- [`tests/tuners/test_scetuning.py::TestSCETuning::test_scetuning_part_mixin`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_scetuning.py): `@unittest.skip('Legacy test cases')`; source SHA-256 `e98c3cbda24aee9a63b1250b3baa727f596aae518e7e7a550d1aac3a7e75be0a`.
- [`tests/tuners/test_swift_restuning.py::TestSwiftResTuning::test_swift_restuning_diffusers_sd`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_restuning.py): `@unittest.skip('swift3.0')`; source SHA-256 `090fca2eece10f4902ac0e709db258722ef5fee90a5ed5e4bcc5f16f64b17f47`.

<a id="representative-history"></a>

### CPU 与昇腾历史覆盖

[逐项索引](../support/representative-history.json)列出第 629 版台账中使用早期框架版本的代表性验证。部分用例缩减了输入规模，部分仅检查功能或按阶段验收。当前发布的验收计数保持不变。原始运行回执未公开。

| 范围 | CPU | 昇腾 | 计数口径 |
|---|---:|---:|---|
| 已验收的官方单测节点 | 295 | 117 | 两侧重叠 89 项，去重后 323 项 |
| 原生与 Jittor 配对场景 | 9 | 28 | 共 37 对，单独统计，不计入单测 |

昇腾另有 4 项未通过。仅执行原生侧的尝试不计入配对。下方各任务列出实际脚本与验证边界。单个流程通过不能证明整目录覆盖、数值一致、训练质量或性能。

<a id="examples-train-tuners-lora"></a>

## LoRA 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lora)

<a id="history-examples-train-tuners-lora"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| 昇腾 | [`examples/train/tuners/lora/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lora/train.sh) | `Qwen/Qwen2.5-7B-Instruct` | LoRA 训练、优化器更新与检查点回读。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | synthetic tiny Llama FP32, Qwen2-0.5B FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 历史通过 · 2 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-lora)<br>[另行适配批次: lora-tiny-save-reload](#adaptation-execution-lora-tiny-save-reload)<br>[另行适配批次: lora-qwen-neftune](#adaptation-execution-lora-qwen-neftune) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `lora-tiny-save-reload` | synthetic tiny Llama, 保存后独立进程重载；输入细节待公开, FP32, Swift ff512877；Jittor/compat 的实跑版本待公开 | 独立原生 PyTorch；183 组跨后端数组，最大差 9.54e-7；原容差待公开 | L1/L2/L3 限定记录；性能未验证; 不覆盖完整官方任务、当前默认固定版本、其他模型或精度；原始测试命令待补 |
| `lora-qwen-neftune` | Qwen2-0.5B, 三步 LoRA + NEFTune 同噪声对照, FP32, Swift ff512877；其他实跑版本待公开 | 同噪声独立对照；5727 项零失败，336 张量更新；阈值待公开 | L1/L2/L3 限定记录；性能未验证; 不覆盖其他噪声、恢复、模型、精度或多卡；不能外推当前默认 pin |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `lora-tiny-save-reload` | 公开 LoRA 保存与新进程恢复测试；原 nodeid 与完整 CLI 待公开 | 13 项通过；仅此选定配置; [批次摘要](#adaptation-execution-lora-tiny-save-reload) |
| `lora-qwen-neftune` | 原始 runner、nodeid 与完整 CLI 待公开 | 选定三步配置通过；不增正式整项验收; [批次摘要](#adaptation-execution-lora-qwen-neftune) |

<a id="adaptation-execution-lora-tiny-save-reload"></a>

### 选定适配批次：lora-tiny-save-reload

实际选定结果：13 项通过；仅此选定配置. L1/L2/L3 限定记录；性能未验证.

配置：synthetic tiny Llama; 保存后独立进程重载；输入细节待公开; FP32; Swift ff512877；Jittor/compat 的实跑版本待公开.

对照与容差：独立原生 PyTorch；183 组跨后端数组，最大差 9.54e-7；原容差待公开.

实际工具 / 命令边界：公开 LoRA 保存与新进程恢复测试；原 nodeid 与完整 CLI 待公开.

限制：不覆盖完整官方任务、当前默认固定版本、其他模型或精度；原始测试命令待补.

[固定旧版公开任务记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-lora). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="adaptation-execution-lora-qwen-neftune"></a>

### 选定适配批次：lora-qwen-neftune

实际选定结果：选定三步配置通过；不增正式整项验收. L1/L2/L3 限定记录；性能未验证.

配置：Qwen2-0.5B; 三步 LoRA + NEFTune 同噪声对照; FP32; Swift ff512877；其他实跑版本待公开.

对照与容差：同噪声独立对照；5727 项零失败，336 张量更新；阈值待公开.

实际工具 / 命令边界：原始 runner、nodeid 与完整 CLI 待公开.

限制：不覆盖其他噪声、恢复、模型、精度或多卡；不能外推当前默认 pin.

[固定旧版公开任务记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-lora). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-train-full"></a>

## 全参数微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full)

<a id="history-examples-train-full"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| 昇腾 | [`examples/train/full/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full/train.sh) | `Qwen/Qwen2.5-7B-Instruct` | 全参数微调，分段核验。未在同一次流程中重载完整优化器。 |

### 设备验证记录


<a id="cuda-4090-examples-train-full"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/train/full/qwen2_5_32b.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full/qwen2_5_32b.sh) | 硬件资源不足 | Qwen2.5-32B BF16 全参 + ZeRO-3，无卸载。按 Adam 的 FP32 一阶、二阶矩计算，仅优化器矩就约 238 GiB，超过 8 卡总显存。 |
| [`examples/train/full/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full/train.sh) | 原并行配置需调整 | Qwen2.5-7B-Instruct BF16 全参，原单卡即使只计权重和 BF16 梯度也超过 24 GiB。需改为多卡分片后预检。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | synthetic tiny Llama FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-full); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-full); 批次明细待补 | 历史复用需按本仓重新核验。 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | synthetic tiny Llama FP32; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-full) |

<a id="examples-train-qlora"></a>

## 量化 LoRA 微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/qlora)

<a id="history-examples-train-qlora"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| 昇腾 | [`examples/train/qlora/bnb/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/qlora/bnb/train.sh) | `Qwen/Qwen2.5-7B-Instruct` | 4 位 NF4，LoRA 秩 8，两次更新后保存并回读。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B NF4; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-qlora); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B NF4; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-qlora) |

<a id="examples-train-grpo"></a>

## GRPO 强化学习

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo)

<a id="history-examples-train-grpo"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| 昇腾 | [`examples/train/grpo/internal/transformers.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/transformers.sh) | `Qwen/Qwen2.5-7B` | GRPO 两步的学习率都为零，未验证非零参数更新。 |

### 设备验证记录


<a id="cuda-4090-examples-train-grpo"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/train/grpo/external/grpo_32b_full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/external/grpo_32b_full.sh) | 硬件资源不足 | Qwen2.5-32B BF16 全参 + ZeRO-3，无卸载。按 Adam 的 FP32 一阶、二阶矩计算，仅优化器矩就约 238 GiB，超过 8 卡总显存。 |
| [`examples/train/grpo/external/grpo_7b.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/external/grpo_7b.sh) | 硬件资源不足 | Qwen2.5-7B-Instruct BF16 全参 ZeRO-2，无卸载。8 卡时，每卡完整低精度权重加 FP32 主权重和 Adam 矩分片就约 24.8 GiB，还未计梯度。 |
| [`examples/train/grpo/external/moe_full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/external/moe_full.sh) | 原并行配置需调整 | Qwen3-30B-A3B 的未量化 BF16 rollout 权重约 56 GiB。外置 rollout 示例单卡加载。训练卡与推理卡必须重新分配。 |
| [`examples/train/grpo/external/moe_lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/external/moe_lora.sh) | 原并行配置需调整 | Qwen3-30B-A3B 的未量化 BF16 rollout 权重约 56 GiB。外置 rollout 示例单卡加载。训练卡与推理卡必须重新分配。 |
| [`examples/train/grpo/internal/moe_full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/moe_full.sh) | 原并行配置需调整 | Qwen3-30B-A3B 的未量化 BF16 rollout 权重约 56 GiB。原 colocate rollout 为 TP=2，每卡仅权重约 28 GiB。提高 TP 后还需重算引擎预算。 |
| [`examples/train/grpo/internal/moe_lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/moe_lora.sh) | 原并行配置需调整 | Qwen3-30B-A3B 的未量化 BF16 rollout 权重约 56 GiB。原 colocate rollout 为 TP=2，每卡仅权重约 28 GiB。提高 TP 后还需重算引擎预算。 |
| [`examples/train/grpo/internal/vllm_72b_4gpu.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/vllm_72b_4gpu.sh) | 原并行配置需调整 | 原 vLLM TP=4，完整 BF16 权重约 134 GiB，分到每卡仍超过 24 GiB。原引擎预算为单卡显存的 55%，需增大 TP 并重算预算。 |
| [`examples/train/grpo/internal/vllm_lora_qwenvl72b.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/vllm_lora_qwenvl72b.sh) | 原并行配置需调整 | 原 vLLM TP=4，完整 BF16 权重约 134 GiB，分到每卡仍超过 24 GiB。原引擎预算为单卡显存的 50%，需增大 TP 并重算预算。 |
| [`examples/train/grpo/multi_node/Qwen2_5_32B_full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/multi_node/Qwen2_5_32B_full.sh) | 硬件资源不足 | Qwen2.5-32B BF16 全参 + ZeRO-3，无卸载。按 Adam 的 FP32 一阶、二阶矩计算，仅优化器矩就约 238 GiB，超过 8 卡总显存。 |
| [`examples/train/grpo/multi_node/colocate_multi_node1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/multi_node/colocate_multi_node1.sh) | 硬件资源不足 | Qwen2.5-Math-7B BF16 全参 ZeRO-2，无卸载。8 卡时，每卡完整低精度权重加 FP32 主权重和 Adam 矩分片就约 24.8 GiB，还未计梯度。 |
| [`examples/train/grpo/multi_node/colocate_multi_node2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/multi_node/colocate_multi_node2.sh) | 硬件资源不足 | Qwen2.5-Math-7B BF16 全参 ZeRO-2，无卸载。8 卡时，每卡完整低精度权重加 FP32 主权重和 Adam 矩分片就约 24.8 GiB，还未计梯度。 |
| [`examples/train/grpo/multi_node/server_multi_node.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/multi_node/server_multi_node.sh) | 多机资源待确认 | 原部署包含两个 rollout 节点和两个训练节点，共 16 卡。需确认能否在 8 卡内重新分配两类进程并保留多机通信。 |
| [`examples/train/grpo/multi_node/train_dlc.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/multi_node/train_dlc.sh) | 多机资源待确认 | 原多机布局每节点 8 卡。需确认 DLC 能否按更少的每节点卡数联合分配，且 rollout 张量并行仍为 4。 |
| [`examples/train/on_policy_distillation.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/on_policy_distillation.sh) | 硬件资源不足 | Qwen3-8B-Base BF16 全参 ZeRO-2，无卸载。8 卡时，每卡完整低精度权重加 FP32 主权重和 Adam 矩分片就约 26.1 GiB，还未计梯度。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-grpo); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-grpo); 批次明细待补 | 历史复用需按本仓重新核验。 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-grpo) |

<a id="examples-train-rlhf-dpo"></a>

## DPO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/dpo)

<a id="history-examples-train-rlhf-dpo"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| 昇腾 | [`examples/train/rlhf/dpo/lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/dpo/lora.sh) | `Qwen/Qwen2.5-7B-Instruct` | DPO 训练和保存。未评估跨框架数值误差。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; 源码版本见固定旧版记录 | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-dpo); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-dpo); 批次明细待补 | 历史复用需按本仓重新核验。 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-dpo) |

<a id="examples-train-rlhf-rm"></a>

## 奖励模型训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/rm)

<a id="history-examples-train-rlhf-rm"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| 昇腾 | [`examples/train/rlhf/rm/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/rm/train.sh) | `Qwen/Qwen2.5-7B-Instruct` | 奖励模型训练、评估、保存与回读。未核验分数相等。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-rm); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-rm); 批次明细待补 | 历史复用需按本仓重新核验。 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-rm) |

<a id="examples-train-rlhf-ppo"></a>

## PPO 强化学习

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/ppo)

<a id="history-examples-train-rlhf-ppo"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| 昇腾 | [`examples/train/rlhf/ppo/lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/ppo/lora.sh) | `PPO LoRA` | PPO 训练与独立回读分开验收。原生父进程的失败记录保留。 |

### 设备验证记录


<a id="cuda-4090-examples-train-rlhf-ppo"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/train/rlhf/ppo/full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/ppo/full.sh) | 硬件资源不足 | Swift 同时训练 8B 策略和由奖励 checkpoint 初始化的 8B 价值模型。两者的 BF16 权重、梯度、FP32 主权重及 Adam 矩保守估算已约 238 GiB，尚未计冻结的参考模型和奖励模型。 |
| [`examples/train/rlhf/ppo/lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/ppo/lora.sh) | 硬件资源不足 | 策略和价值模型各约 8B BF16，ZeRO-2 下两份完整底座同卡约 30 GiB，未计冻结奖励模型。需要共享底座或 ZeRO-3 等能分片权重的方案。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-ppo); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-ppo); 批次明细待补 | 历史复用需按本仓重新核验。 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-ppo) |

<a id="examples-train-rlhf-gkd"></a>

## GKD 知识蒸馏

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/gkd)

<a id="history-examples-train-rlhf-gkd"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| 昇腾 | [`examples/train/rlhf/gkd/full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/gkd/full.sh) | `Qwen/Qwen2.5-7B` | GKD 训练和验证完成，独立重载检查首次失败，另一次回读通过。未连续跑通。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-gkd)<br>[另行适配批次: gkd-qwen-two-modes](#adaptation-execution-gkd-qwen-two-modes) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-gkd); 批次明细待补 | 历史复用需按本仓重新核验。 |


| 选定 CUDA 运行 |
|---|
| [全词表与 top-k 蒸馏各一次更新](cuda-evidence/public-swift-gkd-188171-121.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `gkd-qwen-two-modes` | Qwen2-0.5B, 离线四行文本、batch 1、长度 128、生成上限 32；full-vocab 与 top-k16 各一步, FP32, Swift ff512877；实跑 core/compat 版本待公开 | 独立教师模型；有限非零 loss/梯度/更新、冻结底座、独立 CUDA 重载；数值容差待补 | L1/L3 限定适配；L2/L4 未验证; 未直接运行原上游 GKD 节点；不覆盖 vLLM、远端数据或正式整项验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `gkd-qwen-two-modes` | tools/test_public_swift_gkd_cuda.py::test_public_swift_gkd_full_vocab_and_topk_cuda；完整实跑 CLI 待公开 | 严格 pytest 1 通过、0 失败、0 跳过；fallback 0; [批次摘要](#adaptation-execution-gkd-qwen-two-modes) |

<a id="adaptation-execution-gkd-qwen-two-modes"></a>

### 选定适配批次：gkd-qwen-two-modes

实际选定结果：严格 pytest 1 通过、0 失败、0 跳过；fallback 0. L1/L3 限定适配；L2/L4 未验证.

配置：Qwen2-0.5B; 离线四行文本、batch 1、长度 128、生成上限 32；full-vocab 与 top-k16 各一步; FP32; Swift ff512877；实跑 core/compat 版本待公开.

对照与容差：独立教师模型；有限非零 loss/梯度/更新、冻结底座、独立 CUDA 重载；数值容差待补.

实际工具 / 命令边界：tools/test_public_swift_gkd_cuda.py::test_public_swift_gkd_full_vocab_and_topk_cuda；完整实跑 CLI 待公开.

限制：未直接运行原上游 GKD 节点；不覆盖 vLLM、远端数据或正式整项验收.

[已公开批次报告](https://api.github.com/repos/JittorEcosystem/jittor-ms-swift/git/blobs/6785e93feeb7502341719a6b116c7e8493091495). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-infer"></a>

## 语言模型推理

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer)

<a id="history-examples-infer"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| 昇腾 | [`examples/infer/cli_demo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/cli_demo.sh) | `Qwen/Qwen2.5-1.5B-Instruct` | CLI 推理，提示词和生成的 token ID 及回复文本一致。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | TinyLlama; 源码版本见固定旧版记录 | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer)<br>[另行适配批次: infer-local-dataset-stream](#adaptation-execution-infer-local-dataset-stream) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer); 批次明细待补 | 历史复用需按本仓重新核验。 |


| 选定 CUDA 运行 |
|---|
| [两条本地数据流式推理](cuda-evidence/public-swift-infer-dataset-188171-148.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `infer-local-dataset-stream` | Qwen2.5-1.5B, 本地两行数据集、stream=true；Arrow 用户消息含 role/content/loss/loss_scale, FP32, Swift ff512877；Jittor/compat 实跑版本待公开 | 无独立原生数值参考；仅 CLI 与 CUDA 运行断言 | L1 限定适配；L2/L3/L4 未验证; 未直接完成上游远端 Qwen2-7B/Alpaca 节点、其他后端或模型语义质量 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `infer-local-dataset-stream` | tests/test_public_swift_infer_local_dataset_cuda.py::test_public_swift_infer_stream_two_local_dataset_rows_cuda；实跑 swift infer --val_dataset --stream true，完整参数及路径待公开 | 严格 pytest 1 通过、0 失败、0 跳过；fallback 0; [批次摘要](#adaptation-execution-infer-local-dataset-stream) |

<a id="adaptation-execution-infer-local-dataset-stream"></a>

### 选定适配批次：infer-local-dataset-stream

实际选定结果：严格 pytest 1 通过、0 失败、0 跳过；fallback 0. L1 限定适配；L2/L3/L4 未验证.

配置：Qwen2.5-1.5B; 本地两行数据集、stream=true；Arrow 用户消息含 role/content/loss/loss_scale; FP32; Swift ff512877；Jittor/compat 实跑版本待公开.

对照与容差：无独立原生数值参考；仅 CLI 与 CUDA 运行断言.

实际工具 / 命令边界：tests/test_public_swift_infer_local_dataset_cuda.py::test_public_swift_infer_stream_two_local_dataset_rows_cuda；实跑 swift infer --val_dataset --stream true，完整参数及路径待公开.

限制：未直接完成上游远端 Qwen2-7B/Alpaca 节点、其他后端或模型语义质量.

[已公开批次报告](https://api.github.com/repos/JittorEcosystem/jittor-ms-swift/git/blobs/469ca552d839f140a2fb8854defcf4f897915b8d). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-infer-vllm"></a>

## vLLM 推理

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/vllm)


<a id="cuda-4090-examples-infer-vllm"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/infer/vllm/mtp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/vllm/mtp.sh) | 原并行配置需调整 | 原 vLLM TP=4，完整 BF16 权重约 149 GiB，分到每卡仍超过 24 GiB。原引擎预算为单卡显存的 90%，需增大 TP 并重算预算。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-VL-3B 双卡 TP、Qwen2.5-7B 四卡 DP×TP、Qwen2.5-Omni-7B 双卡 DP | 部分验证 | [CUDA 验收证据](cuda-evidence/official-vllm-cuda.md) | 每个脚本对照四条请求。全量数据和 MTP 待验。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/infer/vllm/mllm_tp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/vllm/mllm_tp.sh) | [限定结果](cuda-evidence/official-vllm-cuda.md) |
| [`examples/infer/vllm/dp_tp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/vllm/dp_tp.sh) | [限定结果](cuda-evidence/official-vllm-cuda.md) |
| [`examples/infer/vllm/mllm_ddp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/vllm/mllm_ddp.sh) | [限定结果](cuda-evidence/official-vllm-cuda.md) |
<a id="examples-deploy"></a>

## 模型服务部署

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; 源码版本见固定旧版记录 | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-deploy)<br>[另行适配批次: deploy-infer-batch](#adaptation-execution-deploy-infer-batch) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


| 选定 CUDA 运行 |
|---|
| [Transformers 公开批量接口返回两条结果](cuda-evidence/public-swift-infer-batch-188171-82.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `deploy-infer-batch` | Qwen2.5-1.5B, HTTP POST /infer/ 两个独立请求；每个 8 completion tokens；stream=true 返回预期 HTTP 400, FP32, Swift ff512877；实跑 core/compat 版本待公开 | 两响应非空且 ID 不同；无独立原生数值参考 | L1 限定适配；L2/L3/L4 未验证; 未覆盖外层 swift 分发器、流式生成、服务并发、其他引擎或答案质量；先前失败仍保留 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `deploy-infer-batch` | test_public_swift_deploy_infer_batch_endpoint_cuda；直接运行官方 swift/cli/deploy.py → deploy_main，完整原始 CLI 待公开 | 严格 pytest 1 通过、0 失败、0 跳过；fallback 0; [批次摘要](#adaptation-execution-deploy-infer-batch) |

<a id="adaptation-execution-deploy-infer-batch"></a>

### 选定适配批次：deploy-infer-batch

实际选定结果：严格 pytest 1 通过、0 失败、0 跳过；fallback 0. L1 限定适配；L2/L3/L4 未验证.

配置：Qwen2.5-1.5B; HTTP POST /infer/ 两个独立请求；每个 8 completion tokens；stream=true 返回预期 HTTP 400; FP32; Swift ff512877；实跑 core/compat 版本待公开.

对照与容差：两响应非空且 ID 不同；无独立原生数值参考.

实际工具 / 命令边界：test_public_swift_deploy_infer_batch_endpoint_cuda；直接运行官方 swift/cli/deploy.py → deploy_main，完整原始 CLI 待公开.

限制：未覆盖外层 swift 分发器、流式生成、服务并发、其他引擎或答案质量；先前失败仍保留.

[已公开批次报告](https://api.github.com/repos/JittorEcosystem/jittor-ms-swift/git/blobs/6c3b44b6729c90f0e49b050bae3a1b8f74f10524). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-export-merge-lora-sh"></a>

## LoRA 权重合并

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/merge_lora.sh)

<a id="history-examples-export-merge-lora-sh"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| 昇腾 | [`examples/export/merge_lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/merge_lora.sh) | `Qwen/Qwen2.5-7B-Instruct` | 两侧各自合并并重新加载 LoRA。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | Qwen2-0.5B SimPO adapter；原合并导出、独立进程重载和一条 FP32 推理输入 | CPU 限定用例通过 | [CPU 合并限定证据](cuda-evidence/merge-lora-simpo-cpu.md) | 程序实际用卡 0，虽分配含一张 GPU；不升级另一个历史 CUDA 配置，早先 CUDA 导出前失败保留。 |
| NVIDIA / CUDA | 固定 merge_lora.sh；本地 Qwen2-0.5B SimPO checkpoint-4、FP32 eager，实际 CUDA 导出与独立重载 | 已验证 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-export-merge-lora-sh)<br>[另行适配批次: merge-lora-simpo-cuda](#adaptation-execution-merge-lora-simpo-cuda) | 选定配置按其证据所登记的 Jittor/compat/Swift 版本通过；仅覆盖登记范围，不表示整套 L1–L4 或集成包全量通过。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-export-merge-lora-sh); 批次明细待补 | 历史复用需按本仓重新核验。 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/export/merge_lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/merge_lora.sh) | [限定结果](cuda-evidence/merge-lora-simpo-cuda.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `merge-lora-simpo-cpu` | Qwen2-0.5B 及四步 SimPO LoRA checkpoint, 原 merge_lora.sh 合并导出，仅解析 checkpoint 占位符；重载后的一条两 token 输入, FP32 CPU；程序实际用卡 0, 固定官方 Swift ff512877；选定本地 checkpoint 与任务局部 CPU 运行时 | adapter 与合并模型独立进程 logits 最大绝对误差 2.10e-5 ≤ 3e-4、相对误差 1.86e-5 ≤ 1e-3；top-1 相同 | CPU 合并与重载选定配置通过；不宣称 CUDA 或性能通过; 此前 CUDA 尝试在导出前失败；历史 CUDA 配置使用另一源码和 adapter |
| `merge-lora-simpo-cuda` | Qwen2-0.5B 及四步 SimPO LoRA checkpoint, 原 merge_lora.sh 合并导出，仅解析 checkpoint 占位符；独立进程重载后的一条两 token 输入, FP32 eager；程序实际使用一张 NVIDIA CUDA GPU, 固定官方 Swift ff512877；任务隔离 Jittor/compat core 507742d | adapter 与合并模型 CUDA logits 最大绝对误差 2.22e-5 ≤ 3e-4、相对误差 2.11e-5 ≤ 1e-3；top-1 相同 | 固定链接选定 CUDA 合并用例通过；训练状态不适用，性能未测; 仅覆盖选定本地 checkpoint 与输入；此前缓存门失败、单列 CPU 结果和旧版 CUDA 历史记录均保留 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `merge-lora-simpo-cpu` | 公开 swift export --adapters $ADAPTER_DIR --merge_lora true，随后独立进程重载合并模型推理 | 导出、重载及外层程序均退出 0；持久化合并产物可继续使用; [批次摘要](#adaptation-execution-merge-lora-simpo-cpu) |
| `merge-lora-simpo-cuda` | 公开 swift export --adapters $ADAPTER_DIR --merge_lora true，随后独立进程 CUDA 重载与推理 | 导出、CUDA 重载及外层程序均退出 0；合并产物可继续使用，CUDA 张量和参数已核，fallback 保持 0; [批次摘要](#adaptation-execution-merge-lora-simpo-cuda) |

<a id="adaptation-execution-merge-lora-simpo-cpu"></a>

### 选定适配批次：merge-lora-simpo-cpu

实际选定结果：导出、重载及外层程序均退出 0；持久化合并产物可继续使用. CPU 合并与重载选定配置通过；不宣称 CUDA 或性能通过.

配置：Qwen2-0.5B 及四步 SimPO LoRA checkpoint; 原 merge_lora.sh 合并导出，仅解析 checkpoint 占位符；重载后的一条两 token 输入; FP32 CPU；程序实际用卡 0; 固定官方 Swift ff512877；选定本地 checkpoint 与任务局部 CPU 运行时.

对照与容差：adapter 与合并模型独立进程 logits 最大绝对误差 2.10e-5 ≤ 3e-4、相对误差 1.86e-5 ≤ 1e-3；top-1 相同.

实际工具 / 命令边界：公开 swift export --adapters $ADAPTER_DIR --merge_lora true，随后独立进程重载合并模型推理.

限制：此前 CUDA 尝试在导出前失败；历史 CUDA 配置使用另一源码和 adapter.

[本地限定证据](cuda-evidence/merge-lora-simpo-cpu.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="adaptation-execution-merge-lora-simpo-cuda"></a>

### 选定适配批次：merge-lora-simpo-cuda

实际选定结果：导出、CUDA 重载及外层程序均退出 0；合并产物可继续使用，CUDA 张量和参数已核，fallback 保持 0. 固定链接选定 CUDA 合并用例通过；训练状态不适用，性能未测.

配置：Qwen2-0.5B 及四步 SimPO LoRA checkpoint; 原 merge_lora.sh 合并导出，仅解析 checkpoint 占位符；独立进程重载后的一条两 token 输入; FP32 eager；程序实际使用一张 NVIDIA CUDA GPU; 固定官方 Swift ff512877；任务隔离 Jittor/compat core 507742d.

对照与容差：adapter 与合并模型 CUDA logits 最大绝对误差 2.22e-5 ≤ 3e-4、相对误差 2.11e-5 ≤ 1e-3；top-1 相同.

实际工具 / 命令边界：公开 swift export --adapters $ADAPTER_DIR --merge_lora true，随后独立进程 CUDA 重载与推理.

限制：仅覆盖选定本地 checkpoint 与输入；此前缓存门失败、单列 CPU 结果和旧版 CUDA 历史记录均保留.

[本地限定证据](cuda-evidence/merge-lora-simpo-cuda.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-eval-llm"></a>

## 语言模型评估

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/llm)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定 ff512877 的 vllm.sh 与 sglang.sh；Qwen2.5-1.5B-Instruct BF16、OpenCompass GSM8K 100 条；实跑适配 Swift 运行时及隔离 SGLang 0.5.9 补丁 | 已验证 · 2 配置 | [固定脚本 CUDA 证据](cuda-evidence/eval-llm-gsm8k100-local.md) | 两条固定脚本在各自选定 CUDA 配置下均完成 100 条 GSM8K 预测和可读 59.00 指标。vLLM 的 Swift 子进程退出 0，但外层回执因数字字符串解析而失败；SGLang 结果依赖所述隔离 0.5.9 补丁，未打补丁的失败保留。实跑适配 Swift 运行时不认证未改的 ff512877 运行时或仓库默认集成栈。逐 token 对齐与额外 1319 条分析不属于固定原例。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/eval/llm/vllm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/llm/vllm.sh) | [限定结果](cuda-evidence/eval-llm-gsm8k100-local.md) |
| [`examples/eval/llm/sglang.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/llm/sglang.sh) | [限定结果](cuda-evidence/eval-llm-gsm8k100-local.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `eval-llm-gsm8k100-two-backends` | Qwen/Qwen2.5-1.5B-Instruct, OpenCompass GSM8K，每个后端 100 条预测, BF16，两个后端分别使用一张 NVIDIA CUDA 卡, 固定官方脚本来自 Swift ff512877；实跑为另一个任务局部适配 Swift 快照；SGLang 后端另用隔离 0.5.9 依赖补丁 | 两条公开流程分别产出 100 条预测及 59.00 可读准确率；逐 token 对齐和额外样本分析不是固定脚本要求 | 两个选定 CUDA 运行配置的固定链接流程通过；评估无训练状态，公开性能不声明; 任务局部适配 Swift 与 SGLang 补丁不代表仓库未修改默认固定栈通过；vLLM 外层 step 保留失败，SGLang 未打补丁的失败及全部原始证据仓外保留 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `eval-llm-gsm8k100-two-backends` | 固定 vllm.sh 与 sglang.sh 分别调用 swift eval --model Qwen/Qwen2.5-1.5B-Instruct --eval_backend OpenCompass --infer_backend BACKEND --eval_limit 100 --eval_dataset gsm8k；本地资产映射和运行时准备见证据页 | vLLM 的 Swift 子进程退出 0，外层回执因数字字符串解析失败；隔离补丁后的 SGLang 流程退出 0、fallback 0。两者各产出 100 条与 59.00 指标，原失败保留; [批次摘要](#adaptation-execution-eval-llm-gsm8k100-two-backends) |

<a id="adaptation-execution-eval-llm-gsm8k100-two-backends"></a>

### 选定适配批次：eval-llm-gsm8k100-two-backends

实际选定结果：vLLM 的 Swift 子进程退出 0，外层回执因数字字符串解析失败；隔离补丁后的 SGLang 流程退出 0、fallback 0。两者各产出 100 条与 59.00 指标，原失败保留. 两个选定 CUDA 运行配置的固定链接流程通过；评估无训练状态，公开性能不声明.

配置：Qwen/Qwen2.5-1.5B-Instruct; OpenCompass GSM8K，每个后端 100 条预测; BF16，两个后端分别使用一张 NVIDIA CUDA 卡; 固定官方脚本来自 Swift ff512877；实跑为另一个任务局部适配 Swift 快照；SGLang 后端另用隔离 0.5.9 依赖补丁.

对照与容差：两条公开流程分别产出 100 条预测及 59.00 可读准确率；逐 token 对齐和额外样本分析不是固定脚本要求.

实际工具 / 命令边界：固定 vllm.sh 与 sglang.sh 分别调用 swift eval --model Qwen/Qwen2.5-1.5B-Instruct --eval_backend OpenCompass --infer_backend BACKEND --eval_limit 100 --eval_dataset gsm8k；本地资产映射和运行时准备见证据页.

限制：任务局部适配 Swift 与 SGLang 补丁不代表仓库未修改默认固定栈通过；vLLM 外层 step 保留失败，SGLang 未打补丁的失败及全部原始证据仓外保留.

[本地限定证据](cuda-evidence/eval-llm-gsm8k100-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-train-pretrain"></a>

## 持续预训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/pretrain)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; 源码版本见固定旧版记录 | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-pretrain)<br>[另行适配批次: pretrain-qwen-one-step](#adaptation-execution-pretrain-qwen-one-step)<br>[另行适配批次: pretrain-qwen-fp16-scaler](#adaptation-execution-pretrain-qwen-fp16-scaler) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-pretrain); 批次明细待补 | 历史复用需按本仓重新核验。 |


| 选定 CUDA 运行 |
|---|
| [八次 FP16 优化尝试及检查点重载](cuda-evidence/public-swift-pretrain-188171-134.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `pretrain-qwen-one-step` | Qwen2-0.5B, 四条本地数据，单次优化器更新，78 个全 token 标签, FP32, Swift 3a2aced / 4.5.2；Jittor/compat 实跑版本待公开 | 有限非零 LoRA 梯度与更新、冻结底座、独立 CUDA checkpoint 重载；数值参考待补 | L1/L3 限定适配；L2/L4 未验证; 未运行原大模型、BF16、多卡或远端数据；不等于官方原节点通过 |
| `pretrain-qwen-fp16-scaler` | Qwen2-0.5B, 四条公开问答，FP32 权重与 FP16 autocast；八次优化尝试, FP16, Swift 3a2aced / 4.5.2；Jittor 2.0.2；实跑 core/compat 版本待公开 | 三次真实溢出跳过后五次非零 LoRA 更新及独立 CUDA checkpoint 重载；独立数值参考待补 | L1/L3 限定适配；L2/L4 未验证; 未直接运行原上游预训练节点；迁入本仓脚本尚未重新 GPU 验证，其他模型、精度及多卡未覆盖 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `pretrain-qwen-one-step` | tools/test_public_swift_pretrain_cuda.py::test_public_swift_pretrain_one_step_cuda_checkpoint_reload；完整实跑 CLI 待公开 | 严格 pytest 1 通过、0 失败、0 跳过；fallback 0; [批次摘要](#adaptation-execution-pretrain-qwen-one-step) |
| `pretrain-qwen-fp16-scaler` | tools/test_public_swift_pretrain_cuda.py::test_public_swift_pretrain_fp16_default_scaler_cuda_checkpoint_reload；完整实跑 CLI 待公开 | 严格 pytest 1 通过、0 失败、0 跳过；fallback 0; [批次摘要](#adaptation-execution-pretrain-qwen-fp16-scaler) |

<a id="adaptation-execution-pretrain-qwen-one-step"></a>

### 选定适配批次：pretrain-qwen-one-step

实际选定结果：严格 pytest 1 通过、0 失败、0 跳过；fallback 0. L1/L3 限定适配；L2/L4 未验证.

配置：Qwen2-0.5B; 四条本地数据，单次优化器更新，78 个全 token 标签; FP32; Swift 3a2aced / 4.5.2；Jittor/compat 实跑版本待公开.

对照与容差：有限非零 LoRA 梯度与更新、冻结底座、独立 CUDA checkpoint 重载；数值参考待补.

实际工具 / 命令边界：tools/test_public_swift_pretrain_cuda.py::test_public_swift_pretrain_one_step_cuda_checkpoint_reload；完整实跑 CLI 待公开.

限制：未运行原大模型、BF16、多卡或远端数据；不等于官方原节点通过.

[已公开批次报告](https://api.github.com/repos/JittorEcosystem/jittor-ms-swift/git/blobs/3f7fb64097494a983814f16c441e61e182dd183d). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="adaptation-execution-pretrain-qwen-fp16-scaler"></a>

### 选定适配批次：pretrain-qwen-fp16-scaler

实际选定结果：严格 pytest 1 通过、0 失败、0 跳过；fallback 0. L1/L3 限定适配；L2/L4 未验证.

配置：Qwen2-0.5B; 四条公开问答，FP32 权重与 FP16 autocast；八次优化尝试; FP16; Swift 3a2aced / 4.5.2；Jittor 2.0.2；实跑 core/compat 版本待公开.

对照与容差：三次真实溢出跳过后五次非零 LoRA 更新及独立 CUDA checkpoint 重载；独立数值参考待补.

实际工具 / 命令边界：tools/test_public_swift_pretrain_cuda.py::test_public_swift_pretrain_fp16_default_scaler_cuda_checkpoint_reload；完整实跑 CLI 待公开.

限制：未直接运行原上游预训练节点；迁入本仓脚本尚未重新 GPU 验证，其他模型、精度及多卡未覆盖.

[已公开批次报告](https://api.github.com/repos/JittorEcosystem/jittor-ms-swift/git/blobs/9bec7ce7336889dfe23e19cf419ba9f27e18388a). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-train-multimodal"></a>

## 多模态联合微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal)

<a id="history-examples-train-multimodal"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| 昇腾 | [`examples/train/multimodal/infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/infer.sh) | `Qwen/Qwen2.5-VL-7B-Instruct` | 各自加载第 2 步检查点，同一条 OCR 样本流式生成最多 8 个 token。两侧文本不同且不完整，未验证公式识别准确率。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-base-to-chat"></a>

## 基础模型对话微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/base_to_chat)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-base-to-chat); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-base-to-chat) |

<a id="examples-infer-transformers"></a>

## Transformers 推理

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/transformers)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 旧版 Qwen2.5-1.5B FP32 配置；另有固定 bert.sh 的两条公开输入 CUDA 用例 | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer-transformers)<br>[另行适配批次: transformers-selected-fp32](#adaptation-execution-transformers-selected-fp32)<br>[另行适配批次: transformers-bert-official-cuda](#adaptation-execution-transformers-bert-official-cuda) | 固定 bert.sh CUDA 功能用例以标签 1、0 通过；旧版 Qwen2.5 FP32 记录仍为历史证据。目录另五个脚本尚缺当前官方入口证据；bert.sh 不宣称数值 L2 或性能通过。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer-transformers); 批次明细待补 | 历史复用需按本仓重新核验。 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/infer/transformers/bert.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/transformers/bert.sh) | [限定结果](cuda-evidence/transformers-bert-official-local.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `transformers-selected-fp32` | Qwen2.5-1.5B, 选定单卡生成与 KV；输入及原 nodeid 待公开, FP32, Swift ff512877；实跑 core/compat 版本待公开 | 232/232 跨后端数组对照；原容差待公开 | L1/L2 限定记录；训练及性能不适用或未验证; 不代表其他推理引擎、模型、精度或当前默认 pin |
| `transformers-bert-official-cuda` | BERT 分类器及原 swift/test_bert adapter, 原 bert.sh 两条中文分类文本，预期标签 1、0, BF16，单张 NVIDIA CUDA GPU, 固定官方 Swift ff512877；任务局部 Jittor compat 运行时 | 原入口两标签按顺序一致；同次独立 logits 数值对照未测 | 固定 bert.sh 功能用例通过；不宣称数值 L2 或性能通过，推理训练状态不适用; 链接目录另五个脚本待测；旧版 Qwen2.5 FP32 记录单列 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `transformers-selected-fp32` | 原始测试工具与完整命令待公开 | 限定 FP32 推理/KV 记录通过; [批次摘要](#adaptation-execution-transformers-selected-fp32) |
| `transformers-bert-official-cuda` | 原 swift infer --adapters swift/test_bert --truncation_strategy right --max_length 512 | 公开 CLI、两次模型输出和外层程序退出 0；真实 CUDA 与零吞掉的 fallback 已核; [批次摘要](#adaptation-execution-transformers-bert-official-cuda) |

<a id="adaptation-execution-transformers-selected-fp32"></a>

### 选定适配批次：transformers-selected-fp32

实际选定结果：限定 FP32 推理/KV 记录通过. L1/L2 限定记录；训练及性能不适用或未验证.

配置：Qwen2.5-1.5B; 选定单卡生成与 KV；输入及原 nodeid 待公开; FP32; Swift ff512877；实跑 core/compat 版本待公开.

对照与容差：232/232 跨后端数组对照；原容差待公开.

实际工具 / 命令边界：原始测试工具与完整命令待公开.

限制：不代表其他推理引擎、模型、精度或当前默认 pin.

[固定旧版公开任务记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer-transformers). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="adaptation-execution-transformers-bert-official-cuda"></a>

### 选定适配批次：transformers-bert-official-cuda

实际选定结果：公开 CLI、两次模型输出和外层程序退出 0；真实 CUDA 与零吞掉的 fallback 已核. 固定 bert.sh 功能用例通过；不宣称数值 L2 或性能通过，推理训练状态不适用.

配置：BERT 分类器及原 swift/test_bert adapter; 原 bert.sh 两条中文分类文本，预期标签 1、0; BF16，单张 NVIDIA CUDA GPU; 固定官方 Swift ff512877；任务局部 Jittor compat 运行时.

对照与容差：原入口两标签按顺序一致；同次独立 logits 数值对照未测.

实际工具 / 命令边界：原 swift infer --adapters swift/test_bert --truncation_strategy right --max_length 512.

限制：链接目录另五个脚本待测；旧版 Qwen2.5 FP32 记录单列.

[本地限定证据](cuda-evidence/transformers-bert-official-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-infer-sglang"></a>

## SGLang 推理

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/sglang)


<a id="cuda-4090-examples-infer-sglang"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/infer/sglang/distill_qwen3_235b.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/sglang/distill_qwen3_235b.sh) | 硬件资源不足 | 235B 未量化权重按 BF16 约 438 GiB。原配方无参数卸载，超过 8 卡合计约 192 GiB。 |
| [`examples/infer/sglang/mtp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/sglang/mtp.sh) | 硬件资源不足 | [GLM-4.5-Air](https://huggingface.co/zai-org/GLM-4.5-Air) 为 106B。原 SGLang MTP 命令未量化或卸载，BF16 权重约 197.4 GiB，超出八卡总显存。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 原始 Qwen2.5-1.5B-Instruct 单卡 demo 与 Qwen3-8B 双卡 TP，BF16 | 已验证 · 2 配置 | [Jittor CUDA demo 证据](cuda-evidence/sglang-demo-201406.md)<br>[TP](cuda-evidence/sglang-tp-201477.md) | 适配后的单卡 demo 返回流式回复。双卡 TP 生成 2000 条非空回复，输入顺序与原生对照一致。证据页记录两组实跑配置。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

[CUDA 诊断证据](cuda-evidence/cuda-follow-up-diagnostics-20261123.md#sglang-inference)


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/infer/sglang/demo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/sglang/demo.sh) | [限定结果](cuda-evidence/sglang-demo-201406.md) |
| [`examples/infer/sglang/tp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/sglang/tp.sh) | [限定结果](cuda-evidence/sglang-tp-201477.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `sglang-demo-201406` | Qwen2.5-1.5B-Instruct, 官方交互请求 Who are you?，流式输出，上限 2048 token, BF16，单张 RTX 4090, Swift ff512877，Jittor/compat 2.0.2 + CUDA 13.0，SGLang 0.4.6 | 单卡原生 PyTorch 对照，两次均生成非空流式回复，功能验收 | 选定 CUDA 流式工作流功能通过; 仅覆盖这组单卡适配配置，TP、默认依赖和性能各有独立验证范围 |
| `sglang-tp-201477` | Qwen3-8B, Alpaca GPT-4 中文验证集 2000 条，8192 上下文，2048 生成上限, BF16，两张 RTX 4090, Swift ff512877，Jittor/compat 2.0.2 + CUDA 13.0，SGLang 0.4.6 | 原生 PyTorch 双卡对照，两边各 2000 条非空回复，输入顺序与标签逐条一致 | 选定 CUDA 双卡 TP 工作流与输入一致性通过; 覆盖该适配配置，采样文本一致性和性能各有独立验证范围 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `sglang-demo-201406` | 同 Step 构建并校验 SM89 kernel，运行官方 demo.sh | 正式单卡 Step 完成，原模型生成非空流式回复，退出码 0; [批次摘要](#adaptation-execution-sglang-demo-201406) |
| `sglang-tp-201477` | 同 Step 构建并校验 SM89 kernel，执行官方 tp.sh | 双 TP rank 完成，Jittor 生成 2000 条非空回复，退出码 0; [批次摘要](#adaptation-execution-sglang-tp-201477) |

<a id="adaptation-execution-sglang-demo-201406"></a>

### 选定适配批次：sglang-demo-201406

实际选定结果：正式单卡 Step 完成，原模型生成非空流式回复，退出码 0. 选定 CUDA 流式工作流功能通过.

配置：Qwen2.5-1.5B-Instruct; 官方交互请求 Who are you?，流式输出，上限 2048 token; BF16，单张 RTX 4090; Swift ff512877，Jittor/compat 2.0.2 + CUDA 13.0，SGLang 0.4.6.

对照与容差：单卡原生 PyTorch 对照，两次均生成非空流式回复，功能验收.

实际工具 / 命令边界：同 Step 构建并校验 SM89 kernel，运行官方 demo.sh.

限制：仅覆盖这组单卡适配配置，TP、默认依赖和性能各有独立验证范围.

[本地限定证据](cuda-evidence/sglang-demo-201406.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="adaptation-execution-sglang-tp-201477"></a>

### 选定适配批次：sglang-tp-201477

实际选定结果：双 TP rank 完成，Jittor 生成 2000 条非空回复，退出码 0. 选定 CUDA 双卡 TP 工作流与输入一致性通过.

配置：Qwen3-8B; Alpaca GPT-4 中文验证集 2000 条，8192 上下文，2048 生成上限; BF16，两张 RTX 4090; Swift ff512877，Jittor/compat 2.0.2 + CUDA 13.0，SGLang 0.4.6.

对照与容差：原生 PyTorch 双卡对照，两边各 2000 条非空回复，输入顺序与标签逐条一致.

实际工具 / 命令边界：同 Step 构建并校验 SM89 kernel，执行官方 tp.sh.

限制：覆盖该适配配置，采样文本一致性和性能各有独立验证范围.

[本地限定证据](cuda-evidence/sglang-tp-201477.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-infer-lmdeploy"></a>

## LMDeploy 推理

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/lmdeploy)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-1.5B BF16, InternVL2.5-1B FP16; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 2 配置 | [LMDeploy 官方 CUDA 验收](cuda-evidence/lmdeploy-official-cuda.md)<br>[另行适配批次: lmdeploy-official-batch-ddp](#adaptation-execution-lmdeploy-official-batch-ddp)<br>[另行适配批次: lmdeploy-official-mllm-tp](#adaptation-execution-lmdeploy-official-mllm-tp) | 两个固定脚本均完成 1,000 条原始输入，顺序与原生 CUDA 基线一致。文本首 token 与独立 PyTorch CUDA 一致。图文候选由独立 Jittor CUDA 进程编码，原生 TurboMind 执行双卡生成。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/infer/lmdeploy/batch_ddp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/lmdeploy/batch_ddp.sh) | [已验证](cuda-evidence/lmdeploy-official-cuda.md#batch-ddp) |
| [`examples/infer/lmdeploy/mllm_tp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/lmdeploy/mllm_tp.sh) | [已验证](cuda-evidence/lmdeploy-official-cuda.md#mllm-tp) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `lmdeploy-official-batch-ddp` | Qwen2.5-1.5B-Instruct, 官方中文 Alpaca 数据 1,000 条, BF16，四张 RTX 4090，DDP, Swift ff512877，LMDeploy 0.9.2.post1，任务局部 Jittor 2.0.2 | 原生 CUDA 核对输入顺序，独立 PyTorch CUDA 首 token 4/4 一致 | 选定 CUDA 推理完成，覆盖原输入与产物; 覆盖登记的模型、输入、拓扑与 TurboMind 后端 |
| `lmdeploy-official-mllm-tp` | InternVL2.5-1B, 官方 CAPTCHA 图像 1,000 张，原图文提示, FP16，双 RTX 4090，TP, Swift ff512877，LMDeploy 0.8.0，任务局部 Jittor 2.0.2 | 原生 PyTorch CUDA 视觉编码及 TurboMind 基线，原图像顺序与预处理数值对照 | 选定 CUDA 推理完成，覆盖原输入与产物; 覆盖登记的模型、输入及拓扑，Jittor 视觉编码与原生 TurboMind 生成分进程运行 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `lmdeploy-official-batch-ddp` | 固定 batch_ddp.sh 和单独的固定首 token 探针 | 原生与候选均生成 1,000 条结果; [批次摘要](#adaptation-execution-lmdeploy-official-batch-ddp) |
| `lmdeploy-official-mllm-tp` | 固定 mllm_tp.sh 和 CPU 预处理探针 | 原生与候选均生成 1,000 条结果; [批次摘要](#adaptation-execution-lmdeploy-official-mllm-tp) |

<a id="adaptation-execution-lmdeploy-official-batch-ddp"></a>

### 选定适配批次：lmdeploy-official-batch-ddp

实际选定结果：原生与候选均生成 1,000 条结果. 选定 CUDA 推理完成，覆盖原输入与产物.

配置：Qwen2.5-1.5B-Instruct; 官方中文 Alpaca 数据 1,000 条; BF16，四张 RTX 4090，DDP; Swift ff512877，LMDeploy 0.9.2.post1，任务局部 Jittor 2.0.2.

对照与容差：原生 CUDA 核对输入顺序，独立 PyTorch CUDA 首 token 4/4 一致.

实际工具 / 命令边界：固定 batch_ddp.sh 和单独的固定首 token 探针.

限制：覆盖登记的模型、输入、拓扑与 TurboMind 后端.

[本地限定证据](cuda-evidence/lmdeploy-official-cuda.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="adaptation-execution-lmdeploy-official-mllm-tp"></a>

### 选定适配批次：lmdeploy-official-mllm-tp

实际选定结果：原生与候选均生成 1,000 条结果. 选定 CUDA 推理完成，覆盖原输入与产物.

配置：InternVL2.5-1B; 官方 CAPTCHA 图像 1,000 张，原图文提示; FP16，双 RTX 4090，TP; Swift ff512877，LMDeploy 0.8.0，任务局部 Jittor 2.0.2.

对照与容差：原生 PyTorch CUDA 视觉编码及 TurboMind 基线，原图像顺序与预处理数值对照.

实际工具 / 命令边界：固定 mllm_tp.sh 和 CPU 预处理探针.

限制：覆盖登记的模型、输入及拓扑，Jittor 视觉编码与原生 TurboMind 生成分进程运行.

[本地限定证据](cuda-evidence/lmdeploy-official-cuda.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-deploy-lora"></a>

## LoRA 服务部署

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/lora)

<a id="history-examples-deploy-lora"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| 昇腾 | [`examples/deploy/lora/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/lora/server.sh) | `Qwen/Qwen2.5-7B-Instruct` | 双 LoRA 服务，三次 HTTP 请求，每次上限 8 个 token。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-7B-Instruct BF16、两个官方 LoRA 适配器、vLLM、单张 RTX 4090 | 已验证 · 1 配置 | [官方三路 CUDA 证据](cuda-evidence/lora-deploy-201829.md)<br>[早期 Transformers 证据](cuda-evidence/lora-service-local.md) | 在 32768 token 上下文配置下，官方服务端和客户端的三条路由通过独立 PyTorch 对照。记录覆盖模型路由、生成响应及任务局部运行时补丁。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/deploy/lora/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/lora/server.sh) | [限定结果](cuda-evidence/lora-deploy-201829.md) |
| [`examples/deploy/lora/client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/lora/client.py) | [限定结果](cuda-evidence/lora-deploy-201829.md) |

server 与 client 入口共享同一组已测服务配置，不累计为两组配置通过。

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-7B-Instruct BF16; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-deploy-lora) |

<a id="examples-app"></a>

## 交互式应用

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/app)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 五个固定版 Swift 应用脚本，各自在单张 RTX 4090 上使用 vLLM 或 SGLang | 已验证 · 5 配置 | [CUDA 应用对照](cuda-evidence/app-qwen2-loopback-local.md) | 五个入口各完成一次 Gradio 交互，PyTorch 与 Jittor 回复一致。图文入口使用一张图片。验证范围为记录中的运行时设置和输入。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `app-qwen2-loopback` | Qwen2-0.5B, 单条本地提示；公开 swift app --base_url 接入本地流式服务；max_new_tokens=8, 实跑有效精度待公开, Swift ff512877 / 4.5.2；Jittor/compat 2.0.2 任务局部运行时；不外推当前默认固定版本 | 确认非空流式响应与服务端 CUDA、fallback 0；无独立 PyTorch 数值对照 | 此选定配置限定 L1/L4；L2 未建立；推理项 L3 不适用; 五个官方入口各验证一个输入，图文应用包含一张图片。视频、最大图文输入、logits 和 worker 回退计数待验证 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `app-qwen2-loopback` | 公开 swift app --base_url；任务局部 test_swift_app_local::test_swift_app_loopback_chat；原完整机器专用命令仓外保留 | 单次本地 Gradio/HTTP 回环：JUnit 1 通过、0 失败、0 跳过；进程退出 0；fallback 0；五个固定版应用入口均在 PyTorch 与 Jittor 的单卡对照中得到一致的 Gradio 聊天回复; [批次摘要](#adaptation-execution-app-qwen2-loopback) |

<a id="adaptation-execution-app-qwen2-loopback"></a>

### 选定适配批次：app-qwen2-loopback

实际选定结果：单次本地 Gradio/HTTP 回环：JUnit 1 通过、0 失败、0 跳过；进程退出 0；fallback 0；五个固定版应用入口均在 PyTorch 与 Jittor 的单卡对照中得到一致的 Gradio 聊天回复. 此选定配置限定 L1/L4；L2 未建立；推理项 L3 不适用.

配置：Qwen2-0.5B; 单条本地提示；公开 swift app --base_url 接入本地流式服务；max_new_tokens=8; 实跑有效精度待公开; Swift ff512877 / 4.5.2；Jittor/compat 2.0.2 任务局部运行时；不外推当前默认固定版本.

对照与容差：确认非空流式响应与服务端 CUDA、fallback 0；无独立 PyTorch 数值对照.

实际工具 / 命令边界：公开 swift app --base_url；任务局部 test_swift_app_local::test_swift_app_loopback_chat；原完整机器专用命令仓外保留.

限制：五个官方入口各验证一个输入，图文应用包含一张图片。视频、最大图文输入、logits 和 worker 回退计数待验证.

[本地限定证据](cuda-evidence/app-qwen2-loopback-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-export-quantize"></a>

## 模型量化导出

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | BNB NF4、GPTQ、FP8 和 AWQ；各脚本配置见下表；[Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 部分验证 | [已公开入口证据](#quantization-entrypoint-evidence) | 已公开的 CUDA 结果按各自配置覆盖固定目录 15/18 个脚本。缺少 CUDA 通过证据：`awq.sh`, `moe/awq.sh`, `moe/gptq.sh`。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


<a id="quantization-entrypoint-evidence"></a>

已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/export/quantize/bert/bnb.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/bert/bnb.sh) | [限定结果](cuda-evidence/quantize-bnb-bert-local.md) |
| [`examples/export/quantize/bert/gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/bert/gptq.sh) | [cuDNN SDPA 下合并、4-bit 导出和重载通过](cuda-evidence/quantize-gptq-bert-local.md#cudnn-sdpa) · [独立单测 · 500 条留出集](validation-d-export-bert-gptq-original-20261205.md) |
| [`examples/export/quantize/bnb.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/bnb.sh) | [限定结果](cuda-evidence/quantize-bnb-qwen25-local.md) |
| [`examples/export/quantize/fp8.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/fp8.sh) | [Qwen2.5-3B-Instruct FP8 导出通过](cuda-evidence/quantize-fp8-qwen25-local.md) · [独立单测 · 512 条困惑度对照](validation-d-export-fp8-native-20261205.md) |
| [`examples/export/quantize/gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/gptq.sh) | [限定结果](cuda-evidence/quantize-gptq-qwen25-local.md) |
| [`examples/export/quantize/gptq_v2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/gptq_v2.sh) | [限定结果](cuda-evidence/quantize-gptqv2-qwen25-local.md) |
| [`examples/export/quantize/mllm/bnb.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/mllm/bnb.sh) | [限定结果](cuda-evidence/quantize-bnb-qwen25vl-local.md) |
| [`examples/export/quantize/mllm/fp8.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/mllm/fp8.sh) | [限定结果](cuda-evidence/quantize-fp8-qwen35-local.md) |
| [`examples/export/quantize/mllm/gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/mllm/gptq.sh) | [限定结果](cuda-evidence/quantize-gptq-qwen25vl-local.md#decord) |
| [`examples/export/quantize/mllm/awq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/mllm/awq.sh) | [限定结果](cuda-evidence/quantize-awq-qwen25vl-local.md#decord-fp16) |
| [`examples/export/quantize/moe/bnb.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/moe/bnb.sh) | [限定结果](cuda-evidence/quantize-bnb-qwen3-moe-local.md#cudnn-sdpa-dequant-linear-expert-sync) |
| [`examples/export/quantize/moe/fp8.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/moe/fp8.sh) | [限定结果](cuda-evidence/quantize-fp8-qwen3-moe-local.md#dual-rtx-4090-cudnn-sdpa-expert-sync) |
| [`examples/export/quantize/omni/gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/omni/gptq.sh) | [限定结果](cuda-evidence/quantize-gptq-qwen25omni-local.md#dual-rtx-4090-export-decord-single-gpu-reload) |
| [`examples/export/quantize/reward_model/bnb.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/reward_model/bnb.sh) | [限定结果](cuda-evidence/quantize-bnb-reward-local.md) |
| [`examples/export/quantize/reward_model/gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/reward_model/gptq.sh) | [限定结果](cuda-evidence/quantize-gptq-reward-local.md) |

BERT GPTQ 默认 FlashAttention 路径仍有数值差异。FP8 导出后追加的广泛回归失败，后续 12 项定向回归通过。独立单测补充质量证据，不重复计入脚本覆盖数。

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `quantize-bnb-qwen2-nf4` | Qwen2-0.5B, 固定五 token 输入；本地完整模型替代原 Qwen2.5-1.5B 指针模型, BNB 4-bit NF4、双重量化, Swift ff512877 / 4.5.2；Jittor 独立适配提交 1b215ccc；原生 Torch 2.11 与 BNB 0.50.2，适配侧 BNB 0.43.3 | 独立原生 Torch/BitsAndBytes CUDA；平均绝对误差 0.061785 ≤ 0.10，相对 L2 0.016716 ≤ 0.10，Top-10 重合 10 ≥ 8 | 限定 L1/L2/L4；仅导出，L3 不适用; 原 Qwen2.5-1.5B 另有下方限定批次；AWQ/GPTQ/FP8、其他模型与性能仍未验证；原生与适配侧 BNB/Triton 版本不同；不作整项通过声明 |
| `quantize-bnb-qwen25-nf4` | Qwen2.5-1.5B-Instruct, 原 bnb.sh 模型的完整本地权重；固定五 token 输入, BNB 4-bit NF4、双重量化, Swift ff512877 / 4.5.2；Jittor 适配提交 1b215ccc；原生 Torch 2.11 与 BNB 0.50.2，适配侧 BNB 0.43.3 | 独立原生 Torch/BitsAndBytes CUDA；平均绝对误差 0.027776 ≤ 0.10，相对 L2 0.011126 ≤ 0.10，Top-10 重合 10 ≥ 8 | 原 bnb.sh Qwen2.5-1.5B 配方限定 L1/L2/L4；仅导出，L3 不适用; 未逐字执行原 shell 文件；此批当时所链接目录其余 17 个脚本未验证；其他模型和性能未验证；不作整项通过声明 |
| `quantize-gptqv2-qwen25` | Qwen2.5-1.5B-Instruct 原公开模型的完整本地副本, 原中英 Alpaca CSV 各 500 行；量化采样 256、batch 1、max_length 2048；重载用固定五 token 输入, GPTQ v2 4-bit 导出；持久化产物以 BF16 重载, Swift ff512877 / 4.5.2；任务局部 Jittor 源码提交 31181733；独立原生 Torch CUDA 对照 | 同输入独立原生 Torch CUDA：logits 平均绝对差 0.016019 ≤ 0.10、相对 L2 0.006035 ≤ 0.10、Top-10 重合 10 ≥ 8 | 原 gptq_v2.sh 模型和数据的限定 L1/L2/L4；仅导出，L3 不适用; 原 shell 未逐字执行；另行 FP16 重载诊断在 BF16 导出下失败，不是验收精度。固定目录四个脚本已有限定证据，其余 14 个及整行尚未验证 |
| `quantize-gptq-qwen25` | Qwen2.5-1.5B-Instruct 原公开模型完整本地副本, 原中英 Alpaca 校准数据各 500 行；256 采样、batch 1、max_length 2048；同一固定五 token 重载输入, GPTQ 4-bit 导出，持久化权重以 BF16 重载, 固定 Swift ff512877 / 4.5.2；任务局部 Jittor 源码提交 31181733；独立原生 Torch CUDA | 同输入独立原生 Torch CUDA：logits 平均绝对差 0.015472 ≤ 0.10，相对 L2 0.005839 ≤ 0.10，Top-10 重合 10 ≥ 8 | 原 gptq.sh 配方限定 L1/L2/旧工作流 L4；仅导出，L3 不适用；公开性能未测; 原 shell 未逐字执行；较早导出后磁盘配额失败及另行 FP16 重载诊断失败保留，FP16 非此次验收精度；不作整行通过声明 |
| `quantize-gptq-reward` | 原公开 InternLM2-1.8B reward 权重, 原中英 Alpaca 校准数据各 1000 行、中文验证 1000 行；同 token ID 的两条固定中文文本对照, 奖励模型 GPTQ 4-bit；max_length 2048，推理 max_batch_size 16, 固定 Swift ff512877 / 4.5.2；任务局部 Jittor 源码提交 31181733；独立原生 Torch CUDA | 同输入独立原生 Torch CUDA：score 最大绝对差 0.000881 ≤ 0.08，相对 L2 0.013053 ≤ 0.02，排序一致 | 原 reward_model/gptq.sh 配方限定 L1/L2/旧工作流 L4；无训练状态，L3 不适用；公开性能未测; 原 shell 的远端 ID 未逐字执行；任务局部修正七个 tokenizer 元数据 ID，旧奖励模型 BNB 解析及越界失败保留；其他模型、脚本及整行未验证 |
| `quantize-bert-bnb-nf4` | 公开中文 BERT 分类模型与 swift/test_bert LoRA adapter, 同一 tokenizer 的两条固定中文分类文本；原生与适配侧 token、mask、标签一致, BNB 4-bit NF4, Swift ff512877 / 4.5.2；Jittor 适配提交 1b215ccc；原生 Torch 2.11 与 BNB 0.50.2，适配侧 BNB 0.43.3 | 独立原生 Torch/BitsAndBytes CUDA：logits 最大绝对差 0.004146 ≤ 0.08，相对 L2 0.002840 ≤ 0.02，两条标签一致 | 此 BERT BNB 配置限定 L1/L2/L4；无训练状态，L3 不适用; 原脚本未逐字执行；仅覆盖 bert/bnb.sh 这一官方例子。此批当时固定目录 18 个脚本中另外 16 个仍未验证；与既有 bnb.sh 两个选定配置分列，不作整行通过声明 |
| `quantize-bnb-reward-nf4` | Shanghai_AI_Laboratory/internlm2-1_8b-reward 原始公开权重, 原示例 alpaca-gpt4-data-zh 前 1000 行与 max_batch_size 16；两条固定中文文本用于独立数值对照, BNB int4 NF4, Swift ff512877 / 4.5.2；Jittor 适配提交 1b215ccc；独立原生 Torch/BitsAndBytes CUDA | 相同两条文本的独立原生 Torch 分数；最大绝对差 0.000434 ≤ 0.08，相对 L2 0.002523 ≤ 0.02，排序一致 | 此 reward_model/bnb.sh 选定配方限定 L1/L2/L4；无训练状态，L3 不适用; 仅原奖励模型 BNB 脚本；本地 tokenizer 将七个奖励特殊 token 映射至原保留 ID，模型权重未改；脚本未逐字执行。此批当时目录其余 15 个官方脚本仍未验证，整行保持部分验证 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `quantize-bnb-qwen2-nf4` | 公开 swift export --quant_method bnb --quant_bits 4 --bnb_4bit_quant_type nf4 --bnb_4bit_use_double_quant true；模型及输出目录由调用方指定；完整任务局部运行器未公开 | 选定单卡 CUDA 导出、持久化重载与数值对照通过；结构测试 1409 通过、4 跳过；早期失败保留; [批次摘要](#adaptation-execution-quantize-bnb-qwen2-nf4) |
| `quantize-bnb-qwen25-nf4` | 公开 swift export 保留原 BNB 量化参数；本地模型路径另加 --model_type qwen2 --template qwen2_5 消除注册歧义；完整任务局部运行器未公开 | 选定单卡 CUDA 导出、持久化重载与数值对照通过；早期路径及模板预检失败保留; [批次摘要](#adaptation-execution-quantize-bnb-qwen25-nf4) |
| `quantize-gptqv2-qwen25` | 公开 swift export --quant_method gptq_v2 --quant_bits 4 --quant_n_samples 256 --quant_batch_size 1 --max_length 2048；完整本地模型副本另指定 --model_type qwen2 --template qwen2_5；完整任务局部运行器仓外保留 | 选定单卡 CUDA 原生与适配侧导出、BF16 持久化重载和数值对照通过，151936 个 logits 均有限；早期失败保留; [批次摘要](#adaptation-execution-quantize-gptqv2-qwen25) |
| `quantize-gptq-qwen25` | 公开 swift export --quant_method gptq --quant_bits 4 --quant_n_samples 256 --quant_batch_size 1 --max_length 2048；完整本地模型副本显式指定 --model_type qwen2 --template qwen2_5；任务局部完整运行器仓外保留 | 选定单卡 CUDA 原生与适配侧导出、持久化 BF16 重载均退出 0；各 151936 个 logits 有限且数值对照通过; [批次摘要](#adaptation-execution-quantize-gptq-qwen25) |
| `quantize-gptq-reward` | 公开 swift export --quant_method gptq --quant_bits 4 --max_length 2048 后 swift infer --max_batch_size 16；原公开数据的校验本地副本替代远端 ID；任务局部完整运行器仓外保留 | 选定单卡 CUDA 原生与适配侧导出、持久化重载和推理退出 0；中文验证产出 1000 条有效 JSONL，独立 score 对照通过; [批次摘要](#adaptation-execution-quantize-gptq-reward) |
| `quantize-bert-bnb-nf4` | 公开 swift export 先合并 LoRA、再以 --quant_bits 4 --quant_method bnb 导出，最后 swift infer；本地路径明确指定 seq_cls、dummy 模板和双标签；完整机器专用运行器仓外保留 | 选定单卡 CUDA 合并、导出、持久化重载、双文本推理和原生数值对照均退出 0；fallback 0; [批次摘要](#adaptation-execution-quantize-bert-bnb-nf4) |
| `quantize-bnb-reward-nf4` | 公开 swift export --quant_bits 4 --quant_method bnb，随后 swift infer --val_dataset <公开数据集>#1000 --max_batch_size 16；本地完整公开模型、数据及派生 tokenizer 路径替代远端 ID；任务局部完整命令仓外保留 | 单卡 CUDA 候选持久化重载、数值对照和公开 infer 1000 条有效 JSONL 均退出 0；fallback 0；前两次失败保留; [批次摘要](#adaptation-execution-quantize-bnb-reward-nf4) |

<a id="adaptation-execution-quantize-bnb-qwen2-nf4"></a>

### 选定适配批次：quantize-bnb-qwen2-nf4

实际选定结果：选定单卡 CUDA 导出、持久化重载与数值对照通过；结构测试 1409 通过、4 跳过；早期失败保留. 限定 L1/L2/L4；仅导出，L3 不适用.

配置：Qwen2-0.5B; 固定五 token 输入；本地完整模型替代原 Qwen2.5-1.5B 指针模型; BNB 4-bit NF4、双重量化; Swift ff512877 / 4.5.2；Jittor 独立适配提交 1b215ccc；原生 Torch 2.11 与 BNB 0.50.2，适配侧 BNB 0.43.3.

对照与容差：独立原生 Torch/BitsAndBytes CUDA；平均绝对误差 0.061785 ≤ 0.10，相对 L2 0.016716 ≤ 0.10，Top-10 重合 10 ≥ 8.

实际工具 / 命令边界：公开 swift export --quant_method bnb --quant_bits 4 --bnb_4bit_quant_type nf4 --bnb_4bit_use_double_quant true；模型及输出目录由调用方指定；完整任务局部运行器未公开.

限制：原 Qwen2.5-1.5B 另有下方限定批次；AWQ/GPTQ/FP8、其他模型与性能仍未验证；原生与适配侧 BNB/Triton 版本不同；不作整项通过声明.

[本地限定证据](cuda-evidence/quantize-bnb-qwen2-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="adaptation-execution-quantize-bnb-qwen25-nf4"></a>

### 选定适配批次：quantize-bnb-qwen25-nf4

实际选定结果：选定单卡 CUDA 导出、持久化重载与数值对照通过；早期路径及模板预检失败保留. 原 bnb.sh Qwen2.5-1.5B 配方限定 L1/L2/L4；仅导出，L3 不适用.

配置：Qwen2.5-1.5B-Instruct; 原 bnb.sh 模型的完整本地权重；固定五 token 输入; BNB 4-bit NF4、双重量化; Swift ff512877 / 4.5.2；Jittor 适配提交 1b215ccc；原生 Torch 2.11 与 BNB 0.50.2，适配侧 BNB 0.43.3.

对照与容差：独立原生 Torch/BitsAndBytes CUDA；平均绝对误差 0.027776 ≤ 0.10，相对 L2 0.011126 ≤ 0.10，Top-10 重合 10 ≥ 8.

实际工具 / 命令边界：公开 swift export 保留原 BNB 量化参数；本地模型路径另加 --model_type qwen2 --template qwen2_5 消除注册歧义；完整任务局部运行器未公开.

限制：未逐字执行原 shell 文件；此批当时所链接目录其余 17 个脚本未验证；其他模型和性能未验证；不作整项通过声明.

[本地限定证据](cuda-evidence/quantize-bnb-qwen25-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="adaptation-execution-quantize-gptqv2-qwen25"></a>

### 选定适配批次：quantize-gptqv2-qwen25

实际选定结果：选定单卡 CUDA 原生与适配侧导出、BF16 持久化重载和数值对照通过，151936 个 logits 均有限；早期失败保留. 原 gptq_v2.sh 模型和数据的限定 L1/L2/L4；仅导出，L3 不适用.

配置：Qwen2.5-1.5B-Instruct 原公开模型的完整本地副本; 原中英 Alpaca CSV 各 500 行；量化采样 256、batch 1、max_length 2048；重载用固定五 token 输入; GPTQ v2 4-bit 导出；持久化产物以 BF16 重载; Swift ff512877 / 4.5.2；任务局部 Jittor 源码提交 31181733；独立原生 Torch CUDA 对照.

对照与容差：同输入独立原生 Torch CUDA：logits 平均绝对差 0.016019 ≤ 0.10、相对 L2 0.006035 ≤ 0.10、Top-10 重合 10 ≥ 8.

实际工具 / 命令边界：公开 swift export --quant_method gptq_v2 --quant_bits 4 --quant_n_samples 256 --quant_batch_size 1 --max_length 2048；完整本地模型副本另指定 --model_type qwen2 --template qwen2_5；完整任务局部运行器仓外保留.

限制：原 shell 未逐字执行；另行 FP16 重载诊断在 BF16 导出下失败，不是验收精度。固定目录四个脚本已有限定证据，其余 14 个及整行尚未验证.

[本地限定证据](cuda-evidence/quantize-gptqv2-qwen25-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="adaptation-execution-quantize-gptq-qwen25"></a>

### 选定适配批次：quantize-gptq-qwen25

实际选定结果：选定单卡 CUDA 原生与适配侧导出、持久化 BF16 重载均退出 0；各 151936 个 logits 有限且数值对照通过. 原 gptq.sh 配方限定 L1/L2/旧工作流 L4；仅导出，L3 不适用；公开性能未测.

配置：Qwen2.5-1.5B-Instruct 原公开模型完整本地副本; 原中英 Alpaca 校准数据各 500 行；256 采样、batch 1、max_length 2048；同一固定五 token 重载输入; GPTQ 4-bit 导出，持久化权重以 BF16 重载; 固定 Swift ff512877 / 4.5.2；任务局部 Jittor 源码提交 31181733；独立原生 Torch CUDA.

对照与容差：同输入独立原生 Torch CUDA：logits 平均绝对差 0.015472 ≤ 0.10，相对 L2 0.005839 ≤ 0.10，Top-10 重合 10 ≥ 8.

实际工具 / 命令边界：公开 swift export --quant_method gptq --quant_bits 4 --quant_n_samples 256 --quant_batch_size 1 --max_length 2048；完整本地模型副本显式指定 --model_type qwen2 --template qwen2_5；任务局部完整运行器仓外保留.

限制：原 shell 未逐字执行；较早导出后磁盘配额失败及另行 FP16 重载诊断失败保留，FP16 非此次验收精度；不作整行通过声明.

[本地限定证据](cuda-evidence/quantize-gptq-qwen25-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="adaptation-execution-quantize-gptq-reward"></a>

### 选定适配批次：quantize-gptq-reward

实际选定结果：选定单卡 CUDA 原生与适配侧导出、持久化重载和推理退出 0；中文验证产出 1000 条有效 JSONL，独立 score 对照通过. 原 reward_model/gptq.sh 配方限定 L1/L2/旧工作流 L4；无训练状态，L3 不适用；公开性能未测.

配置：原公开 InternLM2-1.8B reward 权重; 原中英 Alpaca 校准数据各 1000 行、中文验证 1000 行；同 token ID 的两条固定中文文本对照; 奖励模型 GPTQ 4-bit；max_length 2048，推理 max_batch_size 16; 固定 Swift ff512877 / 4.5.2；任务局部 Jittor 源码提交 31181733；独立原生 Torch CUDA.

对照与容差：同输入独立原生 Torch CUDA：score 最大绝对差 0.000881 ≤ 0.08，相对 L2 0.013053 ≤ 0.02，排序一致.

实际工具 / 命令边界：公开 swift export --quant_method gptq --quant_bits 4 --max_length 2048 后 swift infer --max_batch_size 16；原公开数据的校验本地副本替代远端 ID；任务局部完整运行器仓外保留.

限制：原 shell 的远端 ID 未逐字执行；任务局部修正七个 tokenizer 元数据 ID，旧奖励模型 BNB 解析及越界失败保留；其他模型、脚本及整行未验证.

[本地限定证据](cuda-evidence/quantize-gptq-reward-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="adaptation-execution-quantize-bert-bnb-nf4"></a>

### 选定适配批次：quantize-bert-bnb-nf4

实际选定结果：选定单卡 CUDA 合并、导出、持久化重载、双文本推理和原生数值对照均退出 0；fallback 0. 此 BERT BNB 配置限定 L1/L2/L4；无训练状态，L3 不适用.

配置：公开中文 BERT 分类模型与 swift/test_bert LoRA adapter; 同一 tokenizer 的两条固定中文分类文本；原生与适配侧 token、mask、标签一致; BNB 4-bit NF4; Swift ff512877 / 4.5.2；Jittor 适配提交 1b215ccc；原生 Torch 2.11 与 BNB 0.50.2，适配侧 BNB 0.43.3.

对照与容差：独立原生 Torch/BitsAndBytes CUDA：logits 最大绝对差 0.004146 ≤ 0.08，相对 L2 0.002840 ≤ 0.02，两条标签一致.

实际工具 / 命令边界：公开 swift export 先合并 LoRA、再以 --quant_bits 4 --quant_method bnb 导出，最后 swift infer；本地路径明确指定 seq_cls、dummy 模板和双标签；完整机器专用运行器仓外保留.

限制：原脚本未逐字执行；仅覆盖 bert/bnb.sh 这一官方例子。此批当时固定目录 18 个脚本中另外 16 个仍未验证；与既有 bnb.sh 两个选定配置分列，不作整行通过声明.

[本地限定证据](cuda-evidence/quantize-bnb-bert-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="adaptation-execution-quantize-bnb-reward-nf4"></a>

### 选定适配批次：quantize-bnb-reward-nf4

实际选定结果：单卡 CUDA 候选持久化重载、数值对照和公开 infer 1000 条有效 JSONL 均退出 0；fallback 0；前两次失败保留. 此 reward_model/bnb.sh 选定配方限定 L1/L2/L4；无训练状态，L3 不适用.

配置：Shanghai_AI_Laboratory/internlm2-1_8b-reward 原始公开权重; 原示例 alpaca-gpt4-data-zh 前 1000 行与 max_batch_size 16；两条固定中文文本用于独立数值对照; BNB int4 NF4; Swift ff512877 / 4.5.2；Jittor 适配提交 1b215ccc；独立原生 Torch/BitsAndBytes CUDA.

对照与容差：相同两条文本的独立原生 Torch 分数；最大绝对差 0.000434 ≤ 0.08，相对 L2 0.002523 ≤ 0.02，排序一致.

实际工具 / 命令边界：公开 swift export --quant_bits 4 --quant_method bnb，随后 swift infer --val_dataset <公开数据集>#1000 --max_batch_size 16；本地完整公开模型、数据及派生 tokenizer 路径替代远端 ID；任务局部完整命令仓外保留.

限制：仅原奖励模型 BNB 脚本；本地 tokenizer 将七个奖励特殊 token 映射至原保留 ID，模型权重未改；脚本未逐字执行。此批当时目录其余 15 个官方脚本仍未验证，整行保持部分验证.

[本地限定证据](cuda-evidence/quantize-bnb-reward-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-train-rlhf-opsd"></a>

## OPSD 在线策略蒸馏

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/opsd)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 历史通过 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-opsd); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | 配置待补; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-opsd) |

<a id="examples-train-rlhf-cpo-sh"></a>

## CPO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/cpo.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e)；另有 Swift ff512877、Jittor/compat 507742d 的 Qwen2-0.5B FP32 选定批次 | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-cpo-sh)<br>[另行适配批次: cpo-qwen2-four-step](#adaptation-execution-cpo-qwen2-four-step) | 历史状态对应旧版选定配置；另行当前固定版本批次仅覆盖本地 FP32 四步 CPO，先前外层 step 曾在旧 oracle 失败。原 7B/BF16/双卡/远端配方仍未验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-cpo-sh); 批次明细待补 | 历史复用需按本仓重新核验。 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `cpo-qwen2-four-step` | Qwen2-0.5B, 四条本地偏好数据；公开 CPO sigmoid CLI，先训练再恢复至四步, FP32, Swift ff512877；Jittor/compat 507742d；选定单卡 CUDA 运行时 | 独立原生 PyTorch 对照首批输入，按公开 CPO 训练状态关闭 dropout；chosen/rejected logits、loss 和 96 个裁剪后的 LoRA 梯度满足原 atol=0.002、rtol=0.01 | 仅选定配置的 L1/L2/L3/L4 限定适配; 原 7B、BF16、双卡 DeepSpeed 和远端数据配方未测；不表示官方整项通过 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `cpo-qwen2-four-step` | 公开 swift rlhf CPO 部分训练与恢复 CLI；任务局部独立 Torch oracle；含机器路径的原始完整命令仓外留存 | 两段公开 CLI 子进程均退出 0，修正后的独立 Torch oracle 退出 0；旧 oracle 导致的外层失败仍保留；fallback 0; [批次摘要](#adaptation-execution-cpo-qwen2-four-step) |

<a id="adaptation-execution-cpo-qwen2-four-step"></a>

### 选定适配批次：cpo-qwen2-four-step

实际选定结果：两段公开 CLI 子进程均退出 0，修正后的独立 Torch oracle 退出 0；旧 oracle 导致的外层失败仍保留；fallback 0. 仅选定配置的 L1/L2/L3/L4 限定适配.

配置：Qwen2-0.5B; 四条本地偏好数据；公开 CPO sigmoid CLI，先训练再恢复至四步; FP32; Swift ff512877；Jittor/compat 507742d；选定单卡 CUDA 运行时.

对照与容差：独立原生 PyTorch 对照首批输入，按公开 CPO 训练状态关闭 dropout；chosen/rejected logits、loss 和 96 个裁剪后的 LoRA 梯度满足原 atol=0.002、rtol=0.01.

实际工具 / 命令边界：公开 swift rlhf CPO 部分训练与恢复 CLI；任务局部独立 Torch oracle；含机器路径的原始完整命令仓外留存.

限制：原 7B、BF16、双卡 DeepSpeed 和远端数据配方未测；不表示官方整项通过.

[本地限定证据](cuda-evidence/cpo-qwen2-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-train-rlhf-kto-sh"></a>

## KTO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/kto.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-kto-sh); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-kto-sh); 批次明细待补 | 历史复用需按本仓重新核验。 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-kto-sh) |

<a id="examples-train-rlhf-mpo-sh"></a>

## MPO 混合偏好优化

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/mpo.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定旧版记录中的选定配置; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 历史通过 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-mpo-sh); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | 配置待补; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-mpo-sh) |

<a id="examples-train-rlhf-orpo-sh"></a>

## ORPO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/orpo.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-orpo-sh); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-orpo-sh); 批次明细待补 | 历史复用需按本仓重新核验。 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-orpo-sh) |

<a id="examples-train-rlhf-simpo-sh"></a>

## SIMPO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/simpo.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B, Qwen2-0.5B FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e)；另有 Swift ff512877、Jittor/compat 507742d 的 Qwen2-0.5B FP32 选定批次 | 历史通过 · 2 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-simpo-sh)<br>[另行适配批次: simpo-qwen2-four-step](#adaptation-execution-simpo-qwen2-four-step) | 历史状态对应旧版选定配置；另行当前固定版本批次仅覆盖本地 FP32 四步、公开默认 cpo_alpha=1 的 CPO-SimPO；先前预检失败仍保留。纯 cpo_alpha=0 SimPO 与原 3B/BF16/双卡/远端配方仍未验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-simpo-sh); 批次明细待补 | 历史复用需按本仓重新核验。 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `simpo-qwen2-four-step` | Qwen2-0.5B, 四条本地偏好数据；公开 SimPO 路由 CLI，部分训练后恢复至四步, FP32, Swift ff512877；Jittor/compat 507742d；选定单卡 CUDA 运行时 | 独立原生 PyTorch 对照首批输入；SimPO beta2 gamma1 平均 logprob 边际损失加公开默认 cpo_alpha1 chosen NLL；logits、loss 和 96 个裁剪后 LoRA 梯度满足原 atol=0.002、rtol=0.01 | 仅选定配置的 L1/L2/L3/L4 限定适配; 纯 cpo_alpha0 SimPO 及原 3B、BF16、双卡 DeepSpeed、远端数据配方未测；不表示官方整项通过 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `simpo-qwen2-four-step` | 公开 swift rlhf SimPO 路由部分训练与恢复 CLI；任务局部独立 Torch oracle；含机器路径的原始完整命令仓外留存 | 两段公开 CLI 子进程和独立 Torch oracle 均退出 0；先前预检退出 2 且保留；fallback 0; [批次摘要](#adaptation-execution-simpo-qwen2-four-step) |

<a id="adaptation-execution-simpo-qwen2-four-step"></a>

### 选定适配批次：simpo-qwen2-four-step

实际选定结果：两段公开 CLI 子进程和独立 Torch oracle 均退出 0；先前预检退出 2 且保留；fallback 0. 仅选定配置的 L1/L2/L3/L4 限定适配.

配置：Qwen2-0.5B; 四条本地偏好数据；公开 SimPO 路由 CLI，部分训练后恢复至四步; FP32; Swift ff512877；Jittor/compat 507742d；选定单卡 CUDA 运行时.

对照与容差：独立原生 PyTorch 对照首批输入；SimPO beta2 gamma1 平均 logprob 边际损失加公开默认 cpo_alpha1 chosen NLL；logits、loss 和 96 个裁剪后 LoRA 梯度满足原 atol=0.002、rtol=0.01.

实际工具 / 命令边界：公开 swift rlhf SimPO 路由部分训练与恢复 CLI；任务局部独立 Torch oracle；含机器路径的原始完整命令仓外留存.

限制：纯 cpo_alpha0 SimPO 及原 3B、BF16、双卡 DeepSpeed、远端数据配方未测；不表示官方整项通过.

[本地限定证据](cuda-evidence/simpo-qwen2-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-eval-train-eval"></a>

## 训练与评估联动

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/train_eval)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-eval-train-eval); 批次明细待补 | 选定配置按其证据所登记的 Jittor/compat/Swift 版本通过；仅覆盖登记范围，不表示整套 L1–L4 或集成包全量通过。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-eval-train-eval) |

<a id="examples-eval-eval-url"></a>

## 在线服务评估

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/eval_url)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-0.5B-Instruct BF16，每个流程均用单张 RTX 4090，Swift ff512877 | 已验证 · 2 配置 | [ARC 全量证据](cuda-evidence/eval-url-arc-234026.md) · [GSM8K 流程与 L2 证据](cuda-evidence/eval-url-gsm8k-qwen25-l2-local.md) | 两个固定入口均通过。eval.sh 完成 GSM8K 100 条，准确率 42.0%。demo.py 完成 ARC 全量 3,548 条，准确率 57.13%。独立原生 PyTorch logits 对照覆盖两条 GSM8K 提示。两个流程均使用任务局部 CUDA 运行时。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `eval-url-gsm8k-qwen25-l2` | Qwen2.5-0.5B-Instruct, 两条固定公开 GSM8K 提示，Swift qwen2_5 模板编码, BF16, 选定 Swift ff512877 / 4.5.2；任务局部 Jittor core/compat，不代表仓库默认固定版本；独立原生 PyTorch 2.11 CUDA | 独立原生 PyTorch 使用相同 token IDs、attention mask 与权重；两条输入的全部 logits 和每个位置 argmax 完全相同，原容差 atol=rtol=0.01 不变 | 仅两条选定输入的限定 L2；只读推理对照 L3 不适用; 独立数值对照覆盖两条 GSM8K 提示。GSM8K 100 条有独立流程证据。官方 demo.py 的 ARC 全量结果见配套证据页。 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `eval-url-gsm8k-qwen25-l2` | 任务局部 l2_official_qwen25_r105.py 对照，由实跑 Slurm shell runner 调用；机器专属完整命令仓外留存 | 候选、原生参考与比较均退出 0；两条提示均通过，0 失败、0 跳过，fallback 0；官方 eval.sh 独立流程完成 GSM8K 100 条，准确率 42.0%，服务端零回退; [批次摘要](#adaptation-execution-eval-url-gsm8k-qwen25-l2) |

<a id="adaptation-execution-eval-url-gsm8k-qwen25-l2"></a>

### 选定适配批次：eval-url-gsm8k-qwen25-l2

实际选定结果：候选、原生参考与比较均退出 0；两条提示均通过，0 失败、0 跳过，fallback 0；官方 eval.sh 独立流程完成 GSM8K 100 条，准确率 42.0%，服务端零回退. 仅两条选定输入的限定 L2；只读推理对照 L3 不适用.

配置：Qwen2.5-0.5B-Instruct; 两条固定公开 GSM8K 提示，Swift qwen2_5 模板编码; BF16; 选定 Swift ff512877 / 4.5.2；任务局部 Jittor core/compat，不代表仓库默认固定版本；独立原生 PyTorch 2.11 CUDA.

对照与容差：独立原生 PyTorch 使用相同 token IDs、attention mask 与权重；两条输入的全部 logits 和每个位置 argmax 完全相同，原容差 atol=rtol=0.01 不变.

实际工具 / 命令边界：任务局部 l2_official_qwen25_r105.py 对照，由实跑 Slurm shell runner 调用；机器专属完整命令仓外留存.

限制：独立数值对照覆盖两条 GSM8K 提示。GSM8K 100 条有独立流程证据。官方 demo.py 的 ARC 全量结果见配套证据页。.

[本地限定证据](cuda-evidence/eval-url-gsm8k-qwen25-l2-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-eval-vlm"></a>

## 视觉语言模型评估

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/vlm)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-VL-3B-Instruct BF16、单张 RTX 4090、vLLM PIECEWISE、RealWorldQA 100 样本 | 已验证 · 1 配置 | [单卡 CUDA 评估证据](cuda-evidence/realworldqa-vllm-piecewise-200504.md) | 官方预测与精确匹配评分完成，答对 68/100。另有 eager 对照记录为 67/100。PIECEWISE 实测 280 次 Jittor CUDA Graph 重放，独立原生对照覆盖一张图。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

[CUDA 诊断证据](cuda-evidence/cuda-follow-up-diagnostics-20261123.md#vlm-evaluation)


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/eval/vlm/eval.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/vlm/eval.sh) | [限定结果](cuda-evidence/realworldqa-vllm-piecewise-200504.md#vllm-piecewise) |
| [`examples/eval/vlm/eval.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/vlm/eval.sh) | [限定结果](cuda-evidence/realworldqa-vllm-eager-200113.md#vllm-eager) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-VL-3B-Instruct BF16; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-eval-vlm) |

<a id="examples-train-multimodal-rlhf-dpo"></a>

## 多模态 DPO 训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/dpo)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-VL-7B-Instruct BF16 LoRA、双张 RTX 4090、ZeRO-2、RLAIF-V | 部分验证 | [官方 LoRA 训练证据](cuda-evidence/multimodal-dpo-lora-205724-208492.md) | 官方 lora.sh 完成 1,238 步、最终评估和双卡续训与检查点验收。官方四卡 full.sh 待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/train/multimodal/rlhf/dpo/lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/dpo/lora.sh) | [限定结果](cuda-evidence/multimodal-dpo-lora-205724-208492.md) |
<a id="examples-train-multimodal-rlhf-gkd"></a>

## 多模态 GKD 蒸馏

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/gkd)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-embedding"></a>

## 向量嵌入模型训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/embedding)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; 源码版本见固定旧版记录 | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-embedding); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-embedding) |

<a id="examples-train-reranker"></a>

## 重排序模型训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/reranker)

<a id="history-examples-train-reranker"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| CPU | [`examples/train/reranker/train_reranker.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/reranker/train_reranker.sh) | `iic/gte-reranker-modernbert-base` | ModernBERT 在 SciDocs 重排数据上的训练。 |
| 昇腾 | [`examples/train/reranker/train_reranker.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/reranker/train_reranker.sh) | `iic/gte-reranker-modernbert-base` | ModernBERT 在 SciDocs 重排数据上的训练。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; 源码版本见固定旧版记录 | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-reranker); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-reranker) |

<a id="examples-train-seq-cls"></a>

## 分类与回归训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls)

<a id="history-examples-train-seq-cls"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| CPU | [`examples/train/seq_cls/bert/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/bert/sft.sh) | `AI-ModelScope/bert-base-chinese` | 中文 BERT 分类微调和回读。 |
| CPU | [`examples/train/seq_cls/regression/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/regression/sft.sh) | `Qwen/Qwen2.5-0.5B` | STS-B 单分值回归。 |
| CPU | [`examples/train/seq_cls/qwen2_5/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/qwen2_5/sft.sh) | `Qwen/Qwen2.5-0.5B` | 京东评论二分类 LoRA 微调。 |
| 昇腾 | [`examples/train/seq_cls/bert/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/bert/sft.sh) | `AI-ModelScope/bert-base-chinese` | 中文 BERT 分类微调和回读。 |
| 昇腾 | [`examples/train/seq_cls/qwen2_5/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/qwen2_5/sft.sh) | `Qwen/Qwen2.5-0.5B` | 京东评论二分类 LoRA 微调。 |
| 昇腾 | [`examples/train/seq_cls/regression/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/regression/sft.sh) | `Qwen/Qwen2.5-0.5B` | STS-B 单分值回归。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; 源码版本见固定旧版记录 | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-seq-cls); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-seq-cls) |

<a id="examples-train-agent"></a>

## Agent 微调与损失加权

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/agent)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 单卡 Qwen2.5-3B Hermes LoRA 与四卡 DeepSeek-R1-Distill-Qwen-1.5B ReAct ZeRO-2，BF16，各三个优化步; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 部分验证 | [Hermes LoRA 单卡证据](cuda-evidence/agent-hermes-lora-cuda.md)<br>[ReAct 四卡验收](cuda-evidence/agent-react-four-cuda.md)<br>[ReAct 显存诊断](cuda-evidence/agent-react-cuda-diagnostic.md) | Hermes 训练与两种 LoRA 推理通过。四卡 ReAct 完成三步、评估和保存，后端 fallback 为零。Qwen2.5 全参及 GLM-4 待硬件，完整训练、续训及逐批配对轨迹待验。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

[CUDA 诊断证据](cuda-evidence/cuda-follow-up-diagnostics-20261123.md#agent-training)


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/train/agent/deepseek_r1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/agent/deepseek_r1.sh) | [限定结果](cuda-evidence/agent-react-four-cuda.md) |
| [`examples/train/agent/loss_scale/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/agent/loss_scale/train.sh) | [限定结果](cuda-evidence/agent-hermes-lora-cuda.md) |
| [`examples/train/agent/loss_scale/infer_lora.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/agent/loss_scale/infer_lora.py) | [限定结果](cuda-evidence/agent-hermes-lora-cuda.md#official-lora-inference-lora) |
<a id="examples-train-think-model"></a>

## 推理模型微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/think_model)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 单张 RTX 4090，原 Qwen3-8B 和 DeepSeek-R1-0528-Qwen3-8B，BF16 LoRA，2048 token | 已验证 · 3 配置 | [CUDA 训练证据](cuda-evidence/think-model-cuda.md) | 选定配置按其证据所登记的 Jittor/compat/Swift 版本通过；仅覆盖登记范围，不表示整套 L1–L4 或集成包全量通过。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/train/think_model/qwen3_demo1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/think_model/qwen3_demo1.sh) | [限定结果](cuda-evidence/think-model-cuda.md) |
| [`examples/train/think_model/qwen3_demo2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/think_model/qwen3_demo2.sh) | [限定结果](cuda-evidence/think-model-cuda.md) |
| [`examples/train/think_model/deepseek_r1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/think_model/deepseek_r1.sh) | [限定结果](cuda-evidence/think-model-cuda.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | 配置待补; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-think-model) |

<a id="examples-train-cached-dataset"></a>

## 缓存数据集训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/cached_dataset)


<a id="cuda-4090-examples-train-cached-dataset"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/train/cached_dataset/dpo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/cached_dataset/dpo.sh) | 硬件资源不足 | 缓存阶段之后，Megatron 用 Qwen3-VL-30B 做全参 DPO。训练权重、独立参考权重、FP32 梯度缓冲及未卸载的 Adam 状态同时占用 GPU，超过 8 卡。 |
| [`examples/train/cached_dataset/vlm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/cached_dataset/vlm.sh) | 硬件资源不足 | 仅 [Omni 文本配置](https://huggingface.co/Qwen/Qwen2.5-Omni-7B/blob/main/config.json) 的 28 层及两套词表矩阵已约 7.6B。八卡 ZeRO-2 每 rank 的 BF16 权重加分片 FP32 主权重/Adam 矩约 24.8 GiB，尚未计视觉音频权重和梯度。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-cached-dataset); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-cached-dataset) |

<a id="examples-train-early-stop"></a>

## 早停训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/early_stop)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-1.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-early-stop); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-1.5B; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-early-stop) |

<a id="examples-train-new-special-tokens"></a>

## 新增特殊 token 微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/new_special_tokens)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-new-special-tokens); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-new-special-tokens) |

<a id="examples-train-packing"></a>

## 序列打包训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/packing)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-packing); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-packing); 批次明细待补 | 历史复用需按本仓重新核验。 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-packing) |

<a id="examples-train-padding-free"></a>

## 无填充训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/padding_free)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 历史通过 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-padding-free); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-padding-free); 批次明细待补 | 历史复用需按本仓重新核验。 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | 配置待补; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-padding-free) |

<a id="examples-train-predict-with-generate"></a>

## 生成式训练评估

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/predict_with_generate)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-predict-with-generate); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-predict-with-generate) |

<a id="examples-train-rft"></a>

## 拒绝采样微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rft)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-streaming"></a>

## 流式数据训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/streaming)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定旧版记录中的选定配置; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 历史通过 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-streaming); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | 配置待补; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-streaming) |

<a id="examples-deploy-agent"></a>

## Agent 服务部署

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/agent)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-7B-Instruct BF16、vLLM、Hermes、8192 token 上下文、单张 RTX 4090 | 已验证 · 1 配置 | [CUDA 验收回执](cuda-evidence/agent-deploy-214691.md) · [复现入口](../tools/task_agent_deploy_cuda/run.sh) | 非流式和流式均完成两轮 HTTP 工具调用并通过独立原生 PyTorch 对照。Jittor CUDA worker 四次请求回退均为零。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/deploy/agent/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/agent/server.sh) | [限定结果](cuda-evidence/agent-deploy-214691.md) |
| [`examples/deploy/agent/client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/agent/client.py) | [限定结果](cuda-evidence/agent-deploy-214691.md) |

server 与 client 入口共享同一组已测服务配置，不累计为两组配置通过。

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `agent-deploy-214691` | Qwen2.5-7B-Instruct, 官方北京天气问题，Hermes，8192 token 上下文，流式和非流式各两次请求, BF16，单张 RTX 4090, Swift ff512877；Jittor 与 compat 2.0.2；jittor-vLLM 2.0.0.dev6；vLLM 0.29.0 | 独立 PyTorch 2.11.0 与 vLLM 0.21.0；工具名和参数完全相同，最终天气数据相同 | 所测 HTTP 工作流与语义对照通过；无状态推理无需训练恢复; 限所测工具调用和单卡配置；不含 logits、并发、性能或默认安装栈 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `agent-deploy-214691` | 原始 server.sh 和复现入口中的结构化工具往返客户端；原生另跑官方 client.py | 两套后端进程退出 0；Jittor 的四次请求均由同一 CUDA worker 完成，回退为零; [批次摘要](#adaptation-execution-agent-deploy-214691) |

<a id="adaptation-execution-agent-deploy-214691"></a>

### 选定适配批次：agent-deploy-214691

实际选定结果：两套后端进程退出 0；Jittor 的四次请求均由同一 CUDA worker 完成，回退为零. 所测 HTTP 工作流与语义对照通过；无状态推理无需训练恢复.

配置：Qwen2.5-7B-Instruct; 官方北京天气问题，Hermes，8192 token 上下文，流式和非流式各两次请求; BF16，单张 RTX 4090; Swift ff512877；Jittor 与 compat 2.0.2；jittor-vLLM 2.0.0.dev6；vLLM 0.29.0.

对照与容差：独立 PyTorch 2.11.0 与 vLLM 0.21.0；工具名和参数完全相同，最终天气数据相同.

实际工具 / 命令边界：原始 server.sh 和复现入口中的结构化工具往返客户端；原生另跑官方 client.py.

限制：限所测工具调用和单卡配置；不含 logits、并发、性能或默认安装栈.

[本地限定证据](cuda-evidence/agent-deploy-214691.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-deploy-bert"></a>

## BERT 服务部署

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/bert)

<a id="history-examples-deploy-bert"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| CPU | [`examples/deploy/bert/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/bert/server.sh) | `AI-ModelScope/bert-base-chinese` | BERT HTTP 服务及客户端请求。 |
| 昇腾 | [`examples/deploy/bert/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/bert/server.sh) | `AI-ModelScope/bert-base-chinese` | BERT HTTP 服务及客户端请求。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 本地 BERT 分类模型与 adapter，BF16；实跑 Swift 4.5.2、任务局部 Jittor/compat 2.0.2 | 已验证 · 1 配置 | [本地限定证据](cuda-evidence/bert-deploy-local.md) | 固定链接的 server.sh 与 client.py 流程在这一组已测 CUDA 配置下完成：服务与客户端 L1/L4，加同资产独立 CUDA logits L2；L3 不适用。任务局部运行时不代表仓库默认 Jittor/compat 固定版本通过；其他资产、输入及早期失败仍留在范围外。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/deploy/bert/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/bert/server.sh) | [限定结果](cuda-evidence/bert-deploy-local.md) |
| [`examples/deploy/bert/client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/bert/client.py) | [限定结果](cuda-evidence/bert-deploy-local.md) |

server 与 client 入口共享同一组已测服务配置，不累计为两组配置通过。

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `bert-deploy-local` | BERT 中文分类模型与 swift/test_bert adapter, 两条公开中文文本，经原始 Swift BERT 服务和独立 InferClient 客户端, BF16, Swift ff512877 / 4.5.2；任务局部 Jittor/compat 2.0.2；不外推仓库默认安装栈 | 复用同一模型、adapter、tokenizer、BF16 和两条文本的独立 PyTorch 2.11 CUDA logits 对照；tokens、mask、标签相同；最大绝对差 0.01416786，原阈值 atol 0.08、rtol 0.02。服务 HTTP 本身只返回标签 | 此选定配置限定 L1/L2/L4；L2 数值证据来自同资产的独立推理批次，不是服务 HTTP logits；无状态服务的 L3 不适用; 固定链接仅 server.sh 与 client.py，该已测配置的适用 L1/L2/L4 已完成；早期两次失败保留；不覆盖其他模型、输入、精度、服务引擎或仓库默认 Jittor/compat 固定版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `bert-deploy-local` | 原始 server.sh 与 client.py；任务局部 test_public_bert_deploy_cuda.py::test_public_bert_cli_http；机器专用完整命令仓外保留 | 选定单卡 CUDA 回归 JUnit 1 通过、0 失败、0 跳过；退出 0；fallback 0; [批次摘要](#adaptation-execution-bert-deploy-local) |

<a id="adaptation-execution-bert-deploy-local"></a>

### 选定适配批次：bert-deploy-local

实际选定结果：选定单卡 CUDA 回归 JUnit 1 通过、0 失败、0 跳过；退出 0；fallback 0. 此选定配置限定 L1/L2/L4；L2 数值证据来自同资产的独立推理批次，不是服务 HTTP logits；无状态服务的 L3 不适用.

配置：BERT 中文分类模型与 swift/test_bert adapter; 两条公开中文文本，经原始 Swift BERT 服务和独立 InferClient 客户端; BF16; Swift ff512877 / 4.5.2；任务局部 Jittor/compat 2.0.2；不外推仓库默认安装栈.

对照与容差：复用同一模型、adapter、tokenizer、BF16 和两条文本的独立 PyTorch 2.11 CUDA logits 对照；tokens、mask、标签相同；最大绝对差 0.01416786，原阈值 atol 0.08、rtol 0.02。服务 HTTP 本身只返回标签.

实际工具 / 命令边界：原始 server.sh 与 client.py；任务局部 test_public_bert_deploy_cuda.py::test_public_bert_cli_http；机器专用完整命令仓外保留.

限制：固定链接仅 server.sh 与 client.py，该已测配置的适用 L1/L2/L4 已完成；早期两次失败保留；不覆盖其他模型、输入、精度、服务引擎或仓库默认 Jittor/compat 固定版本.

[本地限定证据](cuda-evidence/bert-deploy-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-deploy-embedding"></a>

## 向量嵌入服务

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/embedding)

<a id="history-examples-deploy-embedding"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| CPU | [`examples/deploy/embedding/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/embedding/server.sh) | `Qwen/Qwen3-Embedding-0.6B` | 向量服务和客户端请求。 |
| 昇腾 | [`examples/deploy/embedding/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/embedding/server.sh) | `Qwen/Qwen3-Embedding-0.6B` | 向量服务和客户端请求。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen3-Embedding-0.6B BF16、单张 RTX 4090、SGLang 与 vLLM eager | 已验证 · 2 配置 | [官方嵌入 CUDA 证据](cuda-evidence/qwen3-embedding-service-214851-214945.md)<br>[早期本地证据](cuda-evidence/embedding-service-local.md) | 选定配置按其证据所登记的 Jittor/compat/Swift 版本通过；仅覆盖登记范围，不表示整套 L1–L4 或集成包全量通过。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


| 官方入口 | 默认模型 / 后端 | NVIDIA CUDA 结果 |
|---|---|---|
| [`server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/embedding/server.sh) | Qwen/Qwen3-Embedding-0.6B / SGLang | [已验证](cuda-evidence/qwen3-embedding-service-214851-214945.md) |
| [`client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/embedding/client.py) | Qwen/Qwen3-Embedding-0.6B / vLLM | [已验证](cuda-evidence/qwen3-embedding-service-214851-214945.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen3-Embedding-0.6B BF16, Qwen3-Embedding-0.6B BF16; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-deploy-embedding) |

<a id="examples-deploy-reranker"></a>

## 重排序服务

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reranker)

<a id="history-examples-deploy-reranker"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| CPU | [`examples/deploy/reranker/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reranker/server.sh) | `BAAI/bge-reranker-v2-m3` | 重排服务和客户端请求。 |
| 昇腾 | [`examples/deploy/reranker/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reranker/server.sh) | `BAAI/bge-reranker-v2-m3` | 重排服务和客户端请求。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 原 BGE FP32 与 Qwen3-Reranker-0.6B BF16、Torch/vLLM CUDA、三个原入口；[Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 2 配置 | [原服务入口证据](cuda-evidence/reranker-service-original-local.md) | 固定链接内三个官方入口在两组已测 CUDA 配置下全部完成功能验收，并有独立原生分数对照。必要 Swift 补丁仅经本地实跑，个人远端交付未核实；不宣称 Jittor core 或集成默认固定版本通过。早期失败保留，公开性能未测。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/deploy/reranker/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reranker/server.sh) | [限定结果](cuda-evidence/reranker-service-original-local.md#server-sh) |
| [`examples/deploy/reranker/client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reranker/client.py) | [限定结果](cuda-evidence/reranker-service-original-local.md#client-py) |
| [`examples/deploy/reranker/client_generative.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reranker/client_generative.py) | [限定结果](cuda-evidence/reranker-service-original-local.md#client-generative-py) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | BAAI/bge-reranker-v2-m3 FP32, Qwen3-Reranker-0.6B BF16; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-deploy-reranker) |

<a id="examples-deploy-reward-model"></a>

## 奖励模型服务

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reward_model)

<a id="history-examples-deploy-reward-model"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| 昇腾 | [`examples/deploy/reward_model/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reward_model/server.sh) | `Shanghai_AI_Laboratory/internlm2-1_8b-reward` | 奖励模型服务和客户端请求。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | InternLM2 reward; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-deploy-reward-model); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | InternLM2 reward; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-deploy-reward-model) |

<a id="examples-deploy-seq-cls"></a>

## 序列分类服务

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/seq_cls)

<a id="history-examples-deploy-seq-cls"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| CPU | [`examples/deploy/seq_cls/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/seq_cls/server.sh) | `Qwen/Qwen2.5-0.5B` | 用各自的分类适配器部署并请求服务。 |
| 昇腾 | [`examples/deploy/seq_cls/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/seq_cls/server.sh) | `Qwen/Qwen2.5-0.5B` | 用各自的分类适配器部署并请求服务。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 本地 Qwen2 序列分类 checkpoint、FP32、固定 Swift ff512877；任务局部 Jittor 适配版本 | 已验证 · 1 配置 | [当前固定链接证据](cuda-evidence/seq-cls-official-qwen2-local.md)<br>[另行适配批次: seq-cls-http-qwen2](#adaptation-execution-seq-cls-http-qwen2)<br>[另行适配批次: seq-cls-official-qwen2](#adaptation-execution-seq-cls-official-qwen2) | 同一本地 FP32 checkpoint 与固定消息下，链接内 server.sh、client.py 两入口均完成 L1、独立原生 Torch LAST 位置 L2 和工作流 L4；推理 L3 不适用。适配层仅在默认选项未显式指定时选择 Triton 注意力及 NO_COMPILATION。旧未适配及不同池化失败保留；其他 checkpoint、池化语义与默认集成运行时未认证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/deploy/seq_cls/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/seq_cls/server.sh) | [限定结果](cuda-evidence/seq-cls-official-qwen2-local.md) |
| [`examples/deploy/seq_cls/client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/seq_cls/client.py) | [限定结果](cuda-evidence/seq-cls-official-qwen2-local.md) |

server 与 client 入口共享同一组已测服务配置，不累计为两组配置通过。

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `seq-cls-http-qwen2` | local Qwen2 sequence classifier, 本地 checkpoint-8、两标签、长度上限 64、八个顺序 HTTP 请求, FP32, 公开示例源码 88d72795；实跑 Swift 4.6.0.dev0；早于当前固定版本 | 八个 HTTP 分类值与同一 Swift TransformersEngine、同一 checkpoint 的直接推理一致；独立原生 PyTorch L2 尚无 | L1/L4 限定通过；L2 未建立，推理任务 L3 不适用; 不覆盖当前默认固定版本、原配方、外部入口、vLLM、其他模型或分类准确率 |
| `seq-cls-official-qwen2` | 本地 Qwen2 序列分类 checkpoint，两个标签, 固定公开 server.sh 和 client.py 两入口、原消息；仅将 checkpoint 占位符解析为本地模型目录, FP32 CUDA, 固定官方 Swift ff512877；任务局部 Jittor 适配 aebf8f4 个人源码分支；vLLM V1 | 独立原生 PyTorch CUDA 使用同一 checkpoint 和实际 token ID，按 vLLM 的 LAST 位置比较：两入口 logits 最大绝对差 0.0218987 ≤ 0.05、相对 L2 0.00425415 ≤ 0.02、标签均为 1 | 固定链接工作流 L1、独立数值 L2、旧工作流 L4 通过；推理 L3 不适用；公开性能未测; 仅此 checkpoint、FP32、消息及任务局部运行时。旧未适配 FlexAttention/FX 失败、不同默认非 PAD 池化比较失败均保留；其他 checkpoint、显式后端选择及仓库默认集成运行时未验证 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `seq-cls-http-qwen2` | 公开 swift deploy 的 health、model-list 和 chat-completions HTTP 端点；任务局部 pytest；机器专属完整命令仓外留存 | 选定配置 1 通过、0 失败、0 跳过、退出码 0；fallback 0；原失败保留; [批次摘要](#adaptation-execution-seq-cls-http-qwen2) |
| `seq-cls-official-qwen2` | 原 swift deploy server.sh 与原 client.py run_deploy 入口；只解析 checkpoint 占位符；机器专属编排命令仓外留存 | 固定链接两入口均在单张 CUDA 卡上退出 0；2 通过、0 失败、0 跳过；fallback 始终为 0; [批次摘要](#adaptation-execution-seq-cls-official-qwen2) |

<a id="adaptation-execution-seq-cls-http-qwen2"></a>

### 选定适配批次：seq-cls-http-qwen2

实际选定结果：选定配置 1 通过、0 失败、0 跳过、退出码 0；fallback 0；原失败保留. L1/L4 限定通过；L2 未建立，推理任务 L3 不适用.

配置：local Qwen2 sequence classifier; 本地 checkpoint-8、两标签、长度上限 64、八个顺序 HTTP 请求; FP32; 公开示例源码 88d72795；实跑 Swift 4.6.0.dev0；早于当前固定版本.

对照与容差：八个 HTTP 分类值与同一 Swift TransformersEngine、同一 checkpoint 的直接推理一致；独立原生 PyTorch L2 尚无.

实际工具 / 命令边界：公开 swift deploy 的 health、model-list 和 chat-completions HTTP 端点；任务局部 pytest；机器专属完整命令仓外留存.

限制：不覆盖当前默认固定版本、原配方、外部入口、vLLM、其他模型或分类准确率.

[本地限定证据](cuda-evidence/seq-cls-http-qwen2-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="adaptation-execution-seq-cls-official-qwen2"></a>

### 选定适配批次：seq-cls-official-qwen2

实际选定结果：固定链接两入口均在单张 CUDA 卡上退出 0；2 通过、0 失败、0 跳过；fallback 始终为 0. 固定链接工作流 L1、独立数值 L2、旧工作流 L4 通过；推理 L3 不适用；公开性能未测.

配置：本地 Qwen2 序列分类 checkpoint，两个标签; 固定公开 server.sh 和 client.py 两入口、原消息；仅将 checkpoint 占位符解析为本地模型目录; FP32 CUDA; 固定官方 Swift ff512877；任务局部 Jittor 适配 aebf8f4 个人源码分支；vLLM V1.

对照与容差：独立原生 PyTorch CUDA 使用同一 checkpoint 和实际 token ID，按 vLLM 的 LAST 位置比较：两入口 logits 最大绝对差 0.0218987 ≤ 0.05、相对 L2 0.00425415 ≤ 0.02、标签均为 1.

实际工具 / 命令边界：原 swift deploy server.sh 与原 client.py run_deploy 入口；只解析 checkpoint 占位符；机器专属编排命令仓外留存.

限制：仅此 checkpoint、FP32、消息及任务局部运行时。旧未适配 FlexAttention/FX 失败、不同默认非 PAD 池化比较失败均保留；其他 checkpoint、显式后端选择及仓库默认集成运行时未验证.

[本地限定证据](cuda-evidence/seq-cls-official-qwen2-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-train-flash-attention-3"></a>

## FlashAttention 3 训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/flash_attention_3)


<a id="cuda-4090-examples-train-flash-attention-3"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/train/flash_attention_3/transformers.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/flash_attention_3/transformers.sh) | 硬件资源不足 | 原命令显式选择 FlashAttention 3，需要 Hopper。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-liger"></a>

## Liger 加速训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/liger)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-liger); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-liger) |

<a id="examples-train-moe"></a>

## MoE 模型训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/moe)

<a id="history-examples-train-moe"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| 昇腾 | [`examples/train/moe/qwen3_moe.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/moe/qwen3_moe.sh) | `Qwen/Qwen3-30B-A3B-Instruct-2507` | MoE 的 BF16 LoRA 训练、验证和独立进程回读。 |

### 设备验证记录


<a id="cuda-4090-examples-train-moe"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/train/moe/llama4.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/moe/llama4.sh) | 硬件资源不足 | Llama 4 Scout BF16 LoRA + ZeRO-3，无参数卸载。约 109B 总参数，仅 BF16 权重约 203 GiB，超过 8 卡总显存。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 历史通过 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-moe); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | 配置待补; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-moe) |

<a id="examples-train-plugins-loss-scale-sh"></a>

## 自定义损失缩放训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/plugins/loss_scale.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-7B-Instruct BF16; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 1 配置 | [CUDA 验收证据](cuda-evidence/loss-scale-205134-205214.md) | 单张 RTX 4090 使用任务局部源码补丁，原配方训练、独立 PyTorch 对照和新进程续训均通过。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/train/plugins/loss_scale.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/plugins/loss_scale.sh) | [限定结果](cuda-evidence/loss-scale-205134-205214.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `loss-scale-cuda` | Qwen2.5-7B-Instruct, swift/self-cognition#1000，LoRA rank 8，16 次梯度累积, BF16，单张 RTX 4090, Swift ff512877，Jittor cb4804ae 及任务补丁 | 独立 PyTorch，16 个 loss、392 个梯度与 392 个更新按冻结容差验收 | 训练、数值和续训通过，记录速度和显存; 覆盖登记的单卡配置 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `loss-scale-cuda` | 固定 loss_scale.sh 与新进程续训 | 完整 63 步，CUDA fallback 为 0; [批次摘要](#adaptation-execution-loss-scale-cuda) |

<a id="adaptation-execution-loss-scale-cuda"></a>

### 选定适配批次：loss-scale-cuda

实际选定结果：完整 63 步，CUDA fallback 为 0. 训练、数值和续训通过，记录速度和显存.

配置：Qwen2.5-7B-Instruct; swift/self-cognition#1000，LoRA rank 8，16 次梯度累积; BF16，单张 RTX 4090; Swift ff512877，Jittor cb4804ae 及任务补丁.

对照与容差：独立 PyTorch，16 个 loss、392 个梯度与 392 个更新按冻结容差验收.

实际工具 / 命令边界：固定 loss_scale.sh 与新进程续训.

限制：覆盖登记的单卡配置.

[本地限定证据](cuda-evidence/loss-scale-205134-205214.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-train-plugins-tuner-phi4-mm-sh"></a>

## Phi-4 多模态自定义调优器训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/plugins/tuner_phi4_mm.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | Phi-4-multimodal-instruct BF16; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 1 配置 | [CUDA 验收证据](cuda-evidence/phi4-tuner-cuda13.md) | 单张 RTX 4090 使用任务局部源码补丁，原配方训练、独立 PyTorch 对照和新进程续训均通过。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

[CUDA 诊断证据](cuda-evidence/cuda-follow-up-diagnostics-20261123.md#phi4-plugins)


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/train/plugins/tuner_phi4_mm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/plugins/tuner_phi4_mm.sh) | [限定结果](cuda-evidence/phi4-tuner-cuda13.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `phi4-tuner-cuda` | Phi-4-multimodal-instruct, 官方手写 LaTeX OCR，DummyTuner，16 次梯度累积，4 个 worker, BF16，单张 RTX 4090, Swift ff512877，Jittor 01d73a11 及任务补丁，CUDA 13 | 独立 PyTorch，32 个梯度与 32 个 AdamW 更新，最终评估按冻结容差验收 | 训练、数值和续训通过，记录速度和显存; 覆盖登记的单卡配置 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `phi4-tuner-cuda` | 固定 tuner_phi4_mm.sh，从 checkpoint-200 续训 | 完成第 1249 步，CUDA fallback 为 0; [批次摘要](#adaptation-execution-phi4-tuner-cuda) |

<a id="adaptation-execution-phi4-tuner-cuda"></a>

### 选定适配批次：phi4-tuner-cuda

实际选定结果：完成第 1249 步，CUDA fallback 为 0. 训练、数值和续训通过，记录速度和显存.

配置：Phi-4-multimodal-instruct; 官方手写 LaTeX OCR，DummyTuner，16 次梯度累积，4 个 worker; BF16，单张 RTX 4090; Swift ff512877，Jittor 01d73a11 及任务补丁，CUDA 13.

对照与容差：独立 PyTorch，32 个梯度与 32 个 AdamW 更新，最终评估按冻结容差验收.

实际工具 / 命令边界：固定 tuner_phi4_mm.sh，从 checkpoint-200 续训.

限制：覆盖登记的单卡配置.

[本地限定证据](cuda-evidence/phi4-tuner-cuda13.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-sampler-distill"></a>

## 蒸馏数据采样

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/sampler/distill)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 本地 Qwen2 约 0.5B FP32 教师、八条算术样本、MathORM/client、公开 Swift 采样 API | 部分验证 | [本地限定证据](cuda-evidence/sampler-distill-qwen2-local.md) | 仅适配后单卡 L1/L4 限定通过；缺独立 L2，只读采样 L3 不适用。原 Ray/云端/PRM 配方和当前默认安装栈未验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `sampler-distill-qwen2-local` | 本地 Qwen2 约 0.5B 因果语言模型, 八条本地算术样本；每条两个候选；本地教师服务，MathORM，client engine，无 Ray, 教师服务 FP32；采样端有效精度待公开, Swift ff512877 / 4.5.2；Jittor/compat 2.0.2 任务局部运行时；不外推当前默认安装栈 | 输出八条，逐条记录生成与 ORM 事件；无独立 PyTorch 数值对照或答案质量验证 | 此选定配置限定 L1/L4（公开 Swift 采样 API）；L2 未建立；L3 对只读采样不适用; 原 Ray/云端四卡、远端 competition_math、PRM 与数学答案质量未验证；未执行原示例全流程或原上游测试，不增加正式整项通过数 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `sampler-distill-qwen2-local` | 任务局部 pytest 调用公开 Swift SamplingArguments/sampling_main/DistillSampler，并启动 swift deploy 本地教师；原完整机器专用命令仓外保留 | 选定单卡回归 JUnit 1 通过、0 失败、0 跳过，进程退出 0，fallback 0; [批次摘要](#adaptation-execution-sampler-distill-qwen2-local) |

<a id="adaptation-execution-sampler-distill-qwen2-local"></a>

### 选定适配批次：sampler-distill-qwen2-local

实际选定结果：选定单卡回归 JUnit 1 通过、0 失败、0 跳过，进程退出 0，fallback 0. 此选定配置限定 L1/L4（公开 Swift 采样 API）；L2 未建立；L3 对只读采样不适用.

配置：本地 Qwen2 约 0.5B 因果语言模型; 八条本地算术样本；每条两个候选；本地教师服务，MathORM，client engine，无 Ray; 教师服务 FP32；采样端有效精度待公开; Swift ff512877 / 4.5.2；Jittor/compat 2.0.2 任务局部运行时；不外推当前默认安装栈.

对照与容差：输出八条，逐条记录生成与 ORM 事件；无独立 PyTorch 数值对照或答案质量验证.

实际工具 / 命令边界：任务局部 pytest 调用公开 Swift SamplingArguments/sampling_main/DistillSampler，并启动 swift deploy 本地教师；原完整机器专用命令仓外保留.

限制：原 Ray/云端四卡、远端 competition_math、PRM 与数学答案质量未验证；未执行原示例全流程或原上游测试，不增加正式整项通过数.

[本地限定证据](cuda-evidence/sampler-distill-qwen2-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-sampler-sample"></a>

## 模型生成数据采样

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/sampler/sample)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-VL-3B-Instruct、原 Math ORM 与 Qwen2.5-Math-PRM-7B、四张 RTX 4090 | 已验证 · 1 配置 | [官方采样对照](cuda-evidence/sampler-sample-official-231143.md) | PyTorch 与 Jittor 均完成官方采样流程。Jittor 验证了 64 个候选和两种评分，数值等价性未评估。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `sampler-sample-qwen2` | Qwen2-0.5B, 两条本地提示、每条两次采样、共四条 JSONL 输出；Transformers sampler, FP32, 官方示例索引 ff512877；实跑 Swift 4.5.2；下游源码与当前固定版本的对应关系待复验 | 原用户文本和输出结构断言；无独立原生 PyTorch 数值参考，生成质量未评价 | L1 限定通过；L2 未建立，推理任务 L3 不适用，原公开 CLI 的 L4 未建立; 原四卡 vLLM、Qwen2.5-VL-3B、远端数据、PRM/ORM 和语义质量未测；不增加正式整项通过数 |
| `sampler-sample-official-231143` | Qwen2.5-VL-3B-Instruct / Qwen2.5-Math-PRM-7B, competition_math 16 题，每题 4 个候选，输入上限 2048，生成上限 768，使用原 Math ORM 和 PRM, PRM BF16, Swift ff512877；四张 RTX 4090；独立 PyTorch 与 Jittor 运行时 | 独立 PyTorch 运行原配方，保留 22 条偏好记录。验收覆盖候选和评分数量及输出结构 | 官方工作流生成、评分和写出通过；主进程 fallback 为 0；训练验证不适用; 相同官方数据和模型。随机采样与运行时版本差异保留，未建立逐项数值等价性 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `sampler-sample-qwen2` | 任务局部 pytest 直接调用 SwiftSampling.main → VanillaSampler → TransformersEngine；非原公开 shell/CLI；机器专属完整命令仓外留存 | 选定配置 1 通过、0 失败、0 跳过、退出码 0；四条 JSONL 输出；fallback 0; [批次摘要](#adaptation-execution-sampler-sample-qwen2) |
| `sampler-sample-official-231143` | 官方 examples/sampler/sample/sample.sh，任务局部缓存与 vLLM 兼容代码 | PyTorch 与 Jittor 均退出 0；Jittor 生成 64 个候选，ORM 和 PRM 各调用 16 次，保留 23 条偏好记录; [批次摘要](#adaptation-execution-sampler-sample-official-231143) |

<a id="adaptation-execution-sampler-sample-qwen2"></a>

### 选定适配批次：sampler-sample-qwen2

实际选定结果：选定配置 1 通过、0 失败、0 跳过、退出码 0；四条 JSONL 输出；fallback 0. L1 限定通过；L2 未建立，推理任务 L3 不适用，原公开 CLI 的 L4 未建立.

配置：Qwen2-0.5B; 两条本地提示、每条两次采样、共四条 JSONL 输出；Transformers sampler; FP32; 官方示例索引 ff512877；实跑 Swift 4.5.2；下游源码与当前固定版本的对应关系待复验.

对照与容差：原用户文本和输出结构断言；无独立原生 PyTorch 数值参考，生成质量未评价.

实际工具 / 命令边界：任务局部 pytest 直接调用 SwiftSampling.main → VanillaSampler → TransformersEngine；非原公开 shell/CLI；机器专属完整命令仓外留存.

限制：原四卡 vLLM、Qwen2.5-VL-3B、远端数据、PRM/ORM 和语义质量未测；不增加正式整项通过数.

[本地限定证据](cuda-evidence/sampler-sample-qwen2-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="adaptation-execution-sampler-sample-official-231143"></a>

### 选定适配批次：sampler-sample-official-231143

实际选定结果：PyTorch 与 Jittor 均退出 0；Jittor 生成 64 个候选，ORM 和 PRM 各调用 16 次，保留 23 条偏好记录. 官方工作流生成、评分和写出通过；主进程 fallback 为 0；训练验证不适用.

配置：Qwen2.5-VL-3B-Instruct / Qwen2.5-Math-PRM-7B; competition_math 16 题，每题 4 个候选，输入上限 2048，生成上限 768，使用原 Math ORM 和 PRM; PRM BF16; Swift ff512877；四张 RTX 4090；独立 PyTorch 与 Jittor 运行时.

对照与容差：独立 PyTorch 运行原配方，保留 22 条偏好记录。验收覆盖候选和评分数量及输出结构.

实际工具 / 命令边界：官方 examples/sampler/sample/sample.sh，任务局部缓存与 vLLM 兼容代码.

限制：相同官方数据和模型。随机采样与运行时版本差异保留，未建立逐项数值等价性.

[本地限定证据](cuda-evidence/sampler-sample-official-231143.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-custom"></a>

## 自定义模型、数据集与模板

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/custom)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 官方 dataset.py、model.py 和 model_hf.py | 原例 CPU 限定通过 | [CPU 数据集证据](cuda-evidence/custom-dataset-cpu.md)<br>[CPU 自定义模型证据](cuda-evidence/custom-nemotron-cpu.md) | CPU 已验证三个入口。两个模型入口均通过原 Swift/Jinja 输出一致断言。 |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 部分验证 | [CUDA 限定证据](cuda-evidence/custom-qwen2-local.md)<br>[原例 CPU 数据集证据](cuda-evidence/custom-dataset-cpu.md) | 替代 Qwen2 训练配置限定 L1–L4 通过；官方入口的 CPU 结果见 CPU 行。后续 SmolLM2 回归失败保留，不作整行通过。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `custom-qwen2-bounded` | 本地替代 Qwen2-0.5B, 任务局部自定义模型、数据集和模板；训练三步、checkpoint 重载及恢复两步, FP32, Swift ff512877 / 4.5.2；任务局部运行时，不代表仓库默认固定版本 | 独立原生对照，dropout 掩码一致；loss/logits 原阈值 0.005、两组梯度 0.02，实测最大缩放误差 3.03e-6 | 替代配置限定 L1/L2/L3/L4 通过；不代表八个原例任一原配方; 原 dataset.py 另有 CPU 通过；其余七个原例未验证；先前及后续失败保留 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `custom-qwen2-bounded` | 公开 Swift sft CLI 经任务局部运行器；严格节点 test_public_custom_cuda.py::test_custom_public_cli_checkpoint_cuda；机器专用完整命令仓外保留 | 选定单卡 CUDA 1 通过、0 失败、0 跳过、退出 0、fallback 0；独立进程重载通过; [批次摘要](#adaptation-execution-custom-qwen2-bounded) |

<a id="adaptation-execution-custom-qwen2-bounded"></a>

### 选定适配批次：custom-qwen2-bounded

实际选定结果：选定单卡 CUDA 1 通过、0 失败、0 跳过、退出 0、fallback 0；独立进程重载通过. 替代配置限定 L1/L2/L3/L4 通过；不代表八个原例任一原配方.

配置：本地替代 Qwen2-0.5B; 任务局部自定义模型、数据集和模板；训练三步、checkpoint 重载及恢复两步; FP32; Swift ff512877 / 4.5.2；任务局部运行时，不代表仓库默认固定版本.

对照与容差：独立原生对照，dropout 掩码一致；loss/logits 原阈值 0.005、两组梯度 0.02，实测最大缩放误差 3.03e-6.

实际工具 / 命令边界：公开 Swift sft CLI 经任务局部运行器；严格节点 test_public_custom_cuda.py::test_custom_public_cli_checkpoint_cuda；机器专用完整命令仓外保留.

限制：原 dataset.py 另有 CPU 通过；其余七个原例未验证；先前及后续失败保留.

[本地限定证据](cuda-evidence/custom-qwen2-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-ascend-activation-cpu-offload"></a>

## 激活值 CPU 卸载训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/activation_cpu_offload)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 双 RTX 4090，原 Qwen3-8B，BF16 LoRA，FSDP2，最大长度 4096 | 已验证 · 1 配置 | [CUDA 验收证据](cuda-evidence/activation-cpu-offload-qwen3-8b.md) | 同批输入通过两步 PyTorch 对照、模型和优化器分片读回及独立进程续训。证据限于选定的两步配置及其任务局部运行时。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `activation-offload-qwen3-8b` | Qwen3-8B, 中文 Alpaca 原数据、双 rank 各 32 个微批次、最大长度 4096, 双 RTX 4090，BF16 LoRA rank 8，FSDP2, Swift ff512877，任务局部 Jittor f9f543e78 | 独立 PyTorch CUDA，同批输入指纹一致，两步 loss 相对差约 0.105% 和 0.018%，均在 1% 容差内 | 选定双卡配置的功能、数值对照、训练和恢复通过; 证据限于两步和任务局部运行时，整轮训练及性能未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `activation-offload-qwen3-8b` | 固定 train.sh，以独立运行器执行官方配方并核对分片读回及新进程续训 | 两次优化器更新、模型和优化器分片读回、独立进程续训通过，两个 rank 后端回退为零; [批次摘要](#adaptation-execution-activation-offload-qwen3-8b) |

<a id="adaptation-execution-activation-offload-qwen3-8b"></a>

### 选定适配批次：activation-offload-qwen3-8b

实际选定结果：两次优化器更新、模型和优化器分片读回、独立进程续训通过，两个 rank 后端回退为零. 选定双卡配置的功能、数值对照、训练和恢复通过.

配置：Qwen3-8B; 中文 Alpaca 原数据、双 rank 各 32 个微批次、最大长度 4096; 双 RTX 4090，BF16 LoRA rank 8，FSDP2; Swift ff512877，任务局部 Jittor f9f543e78.

对照与容差：独立 PyTorch CUDA，同批输入指纹一致，两步 loss 相对差约 0.105% 和 0.018%，均在 1% 容差内.

实际工具 / 命令边界：固定 train.sh，以独立运行器执行官方配方并核对分片读回及新进程续训.

限制：证据限于两步和任务局部运行时，整轮训练及性能未验收.

[本地限定证据](cuda-evidence/activation-cpu-offload-qwen3-8b.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-export-ollama-sh"></a>

## Ollama 模型导出

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/ollama.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 原始 ollama.sh 使用 Qwen/Qwen2.5-1.5B-Instruct，自动识别模型类型和模板 | 链接内导出 case 在 CPU 通过 | [CPU 原始导出证据](cuda-evidence/ollama-cpu-modelfile-local.md) | 链接内唯一导出入口与独立原生 Torch 生成逐字节一致的 Modelfile；程序实际用卡 0。CUDA 未验证；Ollama create/run 与 GGUF 转换属于独立流程。 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


原脚本在原生 PyTorch 与应用修复的 Jittor 环境中生成了逐字节一致的 489 字节 Modelfile。早期 516 字节记录使用不同的本地路径，并显式指定模型类型和模板。两次仅验证 CPU/meta 导出，具体运行环境与文件哈希见证据。

<a id="examples-export-push-to-hub-sh"></a>

## 模型发布到 Hub

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/push_to_hub.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-infer-demo-agent-py"></a>

## Agent 推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_agent.py)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-1.5B-Instruct BF16、TransformersEngine、单张 RTX 4090 | 已验证 · 1 配置 | [Agent 推理 CUDA 证据](cuda-evidence/agent-demo-bf16-parity.md) | 选定配置按其证据所登记的 Jittor/compat/Swift 版本通过；仅覆盖登记范围，不表示整套 L1–L4 或集成包全量通过。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/infer/demo_agent.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_agent.py) | [已验证](cuda-evidence/agent-demo-bf16-parity.md#infer) |
| `infer_stream` (`demo_agent.py`) | [已验证](cuda-evidence/agent-demo-bf16-parity.md#infer-stream) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `agent-demo-qwen25-direct` | 本地替代 Qwen2.5-1.5B-Instruct, 固定北京天气工具请求与回复；infer 和 infer_stream 两个函数, FP32, 官方 Swift ff512877 / 4.5.2；任务局部 Jittor/compat 2.0.2 和 core 507742d | 断言工具名、参数及本地结果；缺独立原生 logits 数值对照，L2 未闭环 | L1/L4 限定通过；L2 待补；纯推理 L3 不适用; 原较大模型、HTTP 服务、真实外部工具和其他地点未验证；先前 L2 缺口保留 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `agent-demo-qwen25-direct` | 固定 demo_agent.py 直接函数，经任务局部 test_agent_demo_local.py::test_agent_weather_tool_both_modes；机器专用命令仓外保留 | 选定单卡 CUDA 1 通过、0 失败、0 跳过、退出 0、fallback 0；四次工具交互; [批次摘要](#adaptation-execution-agent-demo-qwen25-direct) |

<a id="adaptation-execution-agent-demo-qwen25-direct"></a>

### 选定适配批次：agent-demo-qwen25-direct

实际选定结果：选定单卡 CUDA 1 通过、0 失败、0 跳过、退出 0、fallback 0；四次工具交互. L1/L4 限定通过；L2 待补；纯推理 L3 不适用.

配置：本地替代 Qwen2.5-1.5B-Instruct; 固定北京天气工具请求与回复；infer 和 infer_stream 两个函数; FP32; 官方 Swift ff512877 / 4.5.2；任务局部 Jittor/compat 2.0.2 和 core 507742d.

对照与容差：断言工具名、参数及本地结果；缺独立原生 logits 数值对照，L2 未闭环.

实际工具 / 命令边界：固定 demo_agent.py 直接函数，经任务局部 test_agent_demo_local.py::test_agent_weather_tool_both_modes；机器专用命令仓外保留.

限制：原较大模型、HTTP 服务、真实外部工具和其他地点未验证；先前 L2 缺口保留.

[本地限定证据](cuda-evidence/agent-demo-qwen25-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-infer-demo-bert-py"></a>

## BERT 分类推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_bert.py)

<a id="history-examples-infer-demo-bert-py"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| CPU | [`examples/infer/demo_bert.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_bert.py) | `AI-ModelScope/bert-base-chinese` | 中文分类示例及 CLI 推理。 |
| 昇腾 | [`examples/infer/demo_bert.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_bert.py) | `AI-ModelScope/bert-base-chinese` | 中文分类示例及 CLI 推理。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 官方 BERT LoRA 示例，京东评论 1,000 条及两条公开文本 | CPU 限定用例通过 | [CPU 验收证据](cuda-evidence/bert-infer-login-cpu.md) | Linux 登录节点，零 GPU。数值对照覆盖两条公开输入。 |
| NVIDIA / CUDA | BERT 分类，DAMO_NLP/jd:cls#1000、种子 42 和两条公开文本。[88d 脚本](https://github.com/modelscope/ms-swift/blob/88d727951203256baa564c643c651b6f8d90fd7e/examples/infer/demo_bert.py) 与 ff512 逐字节一致，运行时为 ff512 Swift 4.5.2。 | 已验证 · 1 配置 | [BERT r14 固定配置证据](https://github.com/JittorEcosystem/jittor-ms-swift/blob/0f4aa2ae82052a21ab981ef082721e28be71869c/docs/validation.md#examples-infer-demo-bert-py) | r14 的 L1/L2 通过，logits 对照限两条公开输入。L3 不适用。历史 L4 工作流记录不代表性能达标。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/infer/demo_bert.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_bert.py) | [已验证](cuda-evidence/bert-infer-r14.md) |
<a id="examples-infer-demo-embedding-py"></a>

## 向量嵌入推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_embedding.py)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen3-VL-Embedding-2B BF16, Qwen3-Embedding-4B FP16; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 2 配置 | [原版嵌入 CUDA 验收证据](cuda-evidence/qwen3-demo-embedding-cuda.md)<br>[另行适配批次: qwen3-demo-embedding-vl](#adaptation-execution-qwen3-demo-embedding-vl)<br>[另行适配批次: qwen3-demo-embedding-text](#adaptation-execution-qwen3-demo-embedding-text)<br>[另行适配批次: embedding-infer-qwen2-text](#adaptation-execution-embedding-infer-qwen2-text) | 两个原版分支分别在单张 RTX 4090 上通过 FlashAttention 2 推理及独立 CUDA PyTorch 向量与得分对照，范围为所登记的任务局部运行时。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/infer/demo_embedding.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_embedding.py) | [限定结果](cuda-evidence/qwen3-demo-embedding-cuda.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `qwen3-demo-embedding-vl` | Qwen3-VL-Embedding-2B, 原默认文本与原 JPEG 图文输入，两条 2048 维向量, BF16、FlashAttention 2、单张 RTX 4090, 固定 Swift ff512877，Transformers 4.57.6，任务局部 Jittor 2.0.2，CUDA 13 | 独立原生 PyTorch CUDA，cosine 0.999321, max abs 0.003174, score abs 0.008539 | L1、L2、L4 通过，无状态推理 L3 不适用; 覆盖登记的原始输入、模型、精度和任务局部运行时 |
| `qwen3-demo-embedding-text` | Qwen3-Embedding-4B, 原北京首都查询与对应文本，两条 2560 维向量, FP16、FlashAttention 2、单张 RTX 4090, 固定 Swift ff512877，Transformers 4.57.6，任务局部 Jittor 2.0.2，CUDA 13 | 独立原生 PyTorch CUDA，cosine 0.999997, max abs 0.000427, score abs 0.000600 | L1、L2、L4 通过，无状态推理 L3 不适用; 覆盖登记的原始输入、模型、精度和任务局部运行时 |
| `embedding-infer-qwen2-text` | 本地 Qwen2-0.5B 嵌入 checkpoint，替代原 Qwen3-Embedding-4B, 两条固定公开文本调用 run_qwen3_emb；两条有限 896 维向量, FP32 eager；原示例为 FP16 和 flash_attention_2, 公开示例文件与固定 ff512877 一致，但实际安装 Swift 源码为较早的 88d72795；任务局部运行时 | 新引擎重复与同一 Swift TransformersEngine 直接对照零差，rtol 1e-5、atol 1e-6；缺独立原生 PyTorch L2 | L1/L4 限定通过；独立 L2 待补；纯推理 L3 不适用; 该历史批次采用替代权重，覆盖本地文本函数及同引擎一致性 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `qwen3-demo-embedding-vl` | 固定 demo_embedding.py 的 run_qwen3_vl_emb 入口，作业信息见验收证据 | 单卡 CUDA 退出 0，向量和原始点积断言均通过; [批次摘要](#adaptation-execution-qwen3-demo-embedding-vl) |
| `qwen3-demo-embedding-text` | 固定 demo_embedding.py 的 run_qwen3_emb 入口，作业信息见验收证据 | 单卡 CUDA 退出 0，向量和原始点积断言均通过; [批次摘要](#adaptation-execution-qwen3-demo-embedding-text) |
| `embedding-infer-qwen2-text` | 公开 run_qwen3_emb 函数，经任务局部 test_demo_embedding_public.py::test_public_demo_embedding_text_entry_cuda；机器专用命令仓外保留 | 选定单卡 CUDA 1 通过、0 失败、0 跳过、退出 0、fallback 0；仅同引擎一致性; [批次摘要](#adaptation-execution-embedding-infer-qwen2-text) |

<a id="adaptation-execution-qwen3-demo-embedding-vl"></a>

### 选定适配批次：qwen3-demo-embedding-vl

实际选定结果：单卡 CUDA 退出 0，向量和原始点积断言均通过. L1、L2、L4 通过，无状态推理 L3 不适用.

配置：Qwen3-VL-Embedding-2B; 原默认文本与原 JPEG 图文输入，两条 2048 维向量; BF16、FlashAttention 2、单张 RTX 4090; 固定 Swift ff512877，Transformers 4.57.6，任务局部 Jittor 2.0.2，CUDA 13.

对照与容差：独立原生 PyTorch CUDA，cosine 0.999321, max abs 0.003174, score abs 0.008539.

实际工具 / 命令边界：固定 demo_embedding.py 的 run_qwen3_vl_emb 入口，作业信息见验收证据.

限制：覆盖登记的原始输入、模型、精度和任务局部运行时.

[本地限定证据](cuda-evidence/qwen3-demo-embedding-cuda.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="adaptation-execution-qwen3-demo-embedding-text"></a>

### 选定适配批次：qwen3-demo-embedding-text

实际选定结果：单卡 CUDA 退出 0，向量和原始点积断言均通过. L1、L2、L4 通过，无状态推理 L3 不适用.

配置：Qwen3-Embedding-4B; 原北京首都查询与对应文本，两条 2560 维向量; FP16、FlashAttention 2、单张 RTX 4090; 固定 Swift ff512877，Transformers 4.57.6，任务局部 Jittor 2.0.2，CUDA 13.

对照与容差：独立原生 PyTorch CUDA，cosine 0.999997, max abs 0.000427, score abs 0.000600.

实际工具 / 命令边界：固定 demo_embedding.py 的 run_qwen3_emb 入口，作业信息见验收证据.

限制：覆盖登记的原始输入、模型、精度和任务局部运行时.

[本地限定证据](cuda-evidence/qwen3-demo-embedding-cuda.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="adaptation-execution-embedding-infer-qwen2-text"></a>

### 选定适配批次：embedding-infer-qwen2-text

实际选定结果：选定单卡 CUDA 1 通过、0 失败、0 跳过、退出 0、fallback 0；仅同引擎一致性. L1/L4 限定通过；独立 L2 待补；纯推理 L3 不适用.

配置：本地 Qwen2-0.5B 嵌入 checkpoint，替代原 Qwen3-Embedding-4B; 两条固定公开文本调用 run_qwen3_emb；两条有限 896 维向量; FP32 eager；原示例为 FP16 和 flash_attention_2; 公开示例文件与固定 ff512877 一致，但实际安装 Swift 源码为较早的 88d72795；任务局部运行时.

对照与容差：新引擎重复与同一 Swift TransformersEngine 直接对照零差，rtol 1e-5、atol 1e-6；缺独立原生 PyTorch L2.

实际工具 / 命令边界：公开 run_qwen3_emb 函数，经任务局部 test_demo_embedding_public.py::test_public_demo_embedding_text_entry_cuda；机器专用命令仓外保留.

限制：该历史批次采用替代权重，覆盖本地文本函数及同引擎一致性.

[本地限定证据](cuda-evidence/embedding-infer-qwen2-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-infer-demo-grounding-py"></a>

## 视觉定位推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_grounding.py)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 原始 Qwen2.5-VL-7B-Instruct、swift/test_grounding adapter、BF16、animal.png；[Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 1 配置 | [官方单图证据](cuda-evidence/grounding-animal-qwen25-vl-local.md) | 固定链接的 animal.png 原例在这一组任务局部 CUDA 配置下实跑通过：L1、几何 L2 及工作流 L4；L3 不适用。Swift loader 与 Jittor 修复均已交付各自个人源码分支。旧逐位输出失败与已停止的可选扩展保留。任务局部 Swift loader 与 Jittor 修复不代表仓库默认固定版本；不外推其他图片、模型或公开性能。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

固定上游示例仅使用 `animal.png` 单图。原例 CUDA 输出按类别、目标数、一对一框匹配、IoU ≥ 0.95 和坐标误差 ≤ max(2 像素，对应边长的 0.2%) 复核。约 30 图扩展仅为可选材料，不是结项条件。旧严格输出失败和扩展日志保留；任务局部源码交付及限定结果见下文。


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/infer/demo_grounding.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_grounding.py) | [限定结果](cuda-evidence/grounding-animal-qwen25-vl-local.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `grounding-animal-qwen25-vl` | Qwen2.5-VL-7B-Instruct 与 swift/test_grounding adapter, 原始 animal.png，Task: Object Detection；1036×756 图像中四个 sheep 框, BF16 CUDA, 固定官方 Swift ff512877；任务局部 Swift adapter loader 与 Jittor Conv3d 默认 dtype 修复；两份个人源码分支已交付 | 同原模型、adapter 和原图的独立原生 PyTorch；四框一一匹配，最小 IoU 0.9954、最大坐标差 1 像素；门槛 IoU ≥ 0.95，坐标误差 ≤ max(2 像素，边长 0.2%) | 固定链接原例 L1、几何 L2、旧工作流 L4 通过；推理 L3 不适用；公开性能不声明; 仅限这张原图、原模型与 adapter 的任务局部修复运行时；两份个人源码分支已交付。旧逐位失败及可选扩展终止保留；不外推默认运行时或其他图片 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `grounding-animal-qwen25-vl` | 任务局部 runner 用一张 CUDA 卡执行未修改的 examples/infer/demo_grounding.py；带机器路径的原启动器仓外保留 | 完整官方 CUDA 运行退出 0，四框与图像断言通过、fallback 0。另一可选扩展在单图阶段完成后停止，其外层退出不计通过; [批次摘要](#adaptation-execution-grounding-animal-qwen25-vl) |

<a id="adaptation-execution-grounding-animal-qwen25-vl"></a>

### 选定适配批次：grounding-animal-qwen25-vl

实际选定结果：完整官方 CUDA 运行退出 0，四框与图像断言通过、fallback 0。另一可选扩展在单图阶段完成后停止，其外层退出不计通过. 固定链接原例 L1、几何 L2、旧工作流 L4 通过；推理 L3 不适用；公开性能不声明.

配置：Qwen2.5-VL-7B-Instruct 与 swift/test_grounding adapter; 原始 animal.png，Task: Object Detection；1036×756 图像中四个 sheep 框; BF16 CUDA; 固定官方 Swift ff512877；任务局部 Swift adapter loader 与 Jittor Conv3d 默认 dtype 修复；两份个人源码分支已交付.

对照与容差：同原模型、adapter 和原图的独立原生 PyTorch；四框一一匹配，最小 IoU 0.9954、最大坐标差 1 像素；门槛 IoU ≥ 0.95，坐标误差 ≤ max(2 像素，边长 0.2%).

实际工具 / 命令边界：任务局部 runner 用一张 CUDA 卡执行未修改的 examples/infer/demo_grounding.py；带机器路径的原启动器仓外保留.

限制：仅限这张原图、原模型与 adapter 的任务局部修复运行时；两份个人源码分支已交付。旧逐位失败及可选扩展终止保留；不外推默认运行时或其他图片.

[本地限定证据](cuda-evidence/grounding-animal-qwen25-vl-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-infer-demo-mllm-py"></a>

## 多模态推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_mllm.py)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-Omni-7B BF16、两张 RTX 4090、Transformers FlashAttention 2、默认音频批量及两种流式写法 | 已验证 · 1 配置 | [双卡回执 208861.0](cuda-evidence/demo-mllm-dual-cuda-208861.json) · [复现入口](../tools/task_demo_mllm_dual_cuda/run.sh) | 1,000 条有序请求及两种流式写法均通过独立 PyTorch 对照，各阶段均有两张卡实际执行模型层。验证范围限于记录的任务局部运行时和音频输入路径。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

[CUDA 诊断证据](cuda-evidence/cuda-follow-up-diagnostics-20261123.md#multimodal-inference)


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/infer/demo_mllm.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_mllm.py) | [限定结果](cuda-evidence/demo-mllm-dual-cuda-208861.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-Omni-7B BF16; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer-demo-mllm-py) |

<a id="examples-infer-demo-reranker-py"></a>

## 重排序推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reranker.py)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 原始 Qwen3 文本 FP16 与 Qwen3-VL 视觉 BF16 模型；[Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 2 配置 | [原始文本限定证据](cuda-evidence/reranker-infer-qwen3-text-local.md)<br>[原始视觉限定证据](cuda-evidence/reranker-infer-qwen3-vl-local.md) | 固定链接用例完成（两组已测 CUDA 配置）：默认视觉函数及单独调用的文本函数各有 L1/L2/L4 限定证据，推理 L3 不适用。任务局部 math attention 适配 flash_attention_2 接口，原生 fused FA2 未验。独立的更广 core 门因基线或构建前提失败，不属于此用例验收；其他输入未覆盖，早期失败保留。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/infer/demo_reranker.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reranker.py) | [限定结果](cuda-evidence/reranker-infer-qwen3-vl-local.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `reranker-qwen3-text` | Qwen3-Reranker-4B 原始公开权重, 官方文本函数的一组固定 query/document，85 个编码 token；本地权重路径仅替代远端模型 ID, FP16, Swift ff512877 / 4.5.2；任务局部 Jittor/compat 507742d；独立 PyTorch 2.11 CPU 对照 | 独立原生 PyTorch CPU 同输入打分 0.9982008934；CUDA 0.9982177615；绝对差 0.0000168681 ≤ 0.005 | 原始 Qwen3 文本配方限定 L1/L2/L4；推理无训练状态，L3 不适用; 仅一组文本输入；固定文件的文本函数虽默认注释但已单独调用。flash_attention_2 接口由任务局部 math 后端适配；其他输入、原生 fused FA2 与更广 core 门不在本次验收内 |
| `reranker-qwen3-vl-visual` | Qwen3-VL-Reranker-2B 原始公开权重及官方图像, 固定源码 run_qwen3_vl_reranker 的一组图文输入；候选与参考复用相同的多模态张量, BF16, Swift ff512877 / 4.5.2；Jittor/compat 源码 1d45b307；独立 PyTorch 2.11 CUDA eager 对照 | 独立原生 PyTorch CUDA eager 同张量打分 0.7772998800；适配侧 0.7742131352；绝对差 0.0030867457 ≤ 0.01 | 原始 Qwen3-VL 视觉配方的一组图文输入限定 L1/L2/L4；推理无训练状态，L3 不适用; 仅一组图文输入；这是固定文件直接运行的默认函数。flash_attention_2 接口由任务局部 math 后端适配，不证明原生 fused FA2。原生 SDPA 对照曾超出 0.01 阈值，独立 eager 对照在阈值不变下通过；其他输入与更广 core 门不在本次验收内 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `reranker-qwen3-text` | 固定源码 run_qwen3_reranker 函数；使用核验过的本地公开模型权重及显式 qwen3_reranker 类型消除本地路径歧义；任务局部启动器与完整机器命令仓外保留 | 选定单卡 CUDA 候选与独立 CPU 对照均退出 0；fallback 0；早期启动失败保留; [批次摘要](#adaptation-execution-reranker-qwen3-text) |
| `reranker-qwen3-vl-visual` | 固定源码 run_qwen3_vl_reranker 函数；完整公开权重与官方图像由核验过的本地副本提供；任务局部 math attention 兼容层及机器专用启动器仓外保留 | 单卡 CUDA 视觉函数与独立原生 CUDA eager 对照均退出 0；fallback 0；早期 GQA/导入失败及 SDPA 数值超阈值失败保留; [批次摘要](#adaptation-execution-reranker-qwen3-vl-visual) |

<a id="adaptation-execution-reranker-qwen3-text"></a>

### 选定适配批次：reranker-qwen3-text

实际选定结果：选定单卡 CUDA 候选与独立 CPU 对照均退出 0；fallback 0；早期启动失败保留. 原始 Qwen3 文本配方限定 L1/L2/L4；推理无训练状态，L3 不适用.

配置：Qwen3-Reranker-4B 原始公开权重; 官方文本函数的一组固定 query/document，85 个编码 token；本地权重路径仅替代远端模型 ID; FP16; Swift ff512877 / 4.5.2；任务局部 Jittor/compat 507742d；独立 PyTorch 2.11 CPU 对照.

对照与容差：独立原生 PyTorch CPU 同输入打分 0.9982008934；CUDA 0.9982177615；绝对差 0.0000168681 ≤ 0.005.

实际工具 / 命令边界：固定源码 run_qwen3_reranker 函数；使用核验过的本地公开模型权重及显式 qwen3_reranker 类型消除本地路径歧义；任务局部启动器与完整机器命令仓外保留.

限制：仅一组文本输入；固定文件的文本函数虽默认注释但已单独调用。flash_attention_2 接口由任务局部 math 后端适配；其他输入、原生 fused FA2 与更广 core 门不在本次验收内.

[本地限定证据](cuda-evidence/reranker-infer-qwen3-text-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="adaptation-execution-reranker-qwen3-vl-visual"></a>

### 选定适配批次：reranker-qwen3-vl-visual

实际选定结果：单卡 CUDA 视觉函数与独立原生 CUDA eager 对照均退出 0；fallback 0；早期 GQA/导入失败及 SDPA 数值超阈值失败保留. 原始 Qwen3-VL 视觉配方的一组图文输入限定 L1/L2/L4；推理无训练状态，L3 不适用.

配置：Qwen3-VL-Reranker-2B 原始公开权重及官方图像; 固定源码 run_qwen3_vl_reranker 的一组图文输入；候选与参考复用相同的多模态张量; BF16; Swift ff512877 / 4.5.2；Jittor/compat 源码 1d45b307；独立 PyTorch 2.11 CUDA eager 对照.

对照与容差：独立原生 PyTorch CUDA eager 同张量打分 0.7772998800；适配侧 0.7742131352；绝对差 0.0030867457 ≤ 0.01.

实际工具 / 命令边界：固定源码 run_qwen3_vl_reranker 函数；完整公开权重与官方图像由核验过的本地副本提供；任务局部 math attention 兼容层及机器专用启动器仓外保留.

限制：仅一组图文输入；这是固定文件直接运行的默认函数。flash_attention_2 接口由任务局部 math 后端适配，不证明原生 fused FA2。原生 SDPA 对照曾超出 0.01 阈值，独立 eager 对照在阈值不变下通过；其他输入与更广 core 门不在本次验收内.

[本地限定证据](cuda-evidence/reranker-infer-qwen3-vl-local.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-infer-demo-reward-model-py"></a>

## 奖励模型推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reward_model.py)

<a id="history-examples-infer-demo-reward-model-py"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| 昇腾 | [`examples/infer/demo_reward_model.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reward_model.py) | `Shanghai_AI_Laboratory/internlm2-1_8b-reward` | 奖励模型推理。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | InternLM2 reward; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer-demo-reward-model-py); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | InternLM2 reward; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer-demo-reward-model-py) |

<a id="examples-infer-demo-vllm-reasoning-parser-py"></a>

## 推理输出解析

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_vllm_reasoning_parser.py)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen3-8B BF16、单张 RTX 4090、vLLM PIECEWISE、原始非流式与流式提示 | 已验证 · 1 配置 | [单卡回执 201895.0](cuda-evidence/qwen3-reasoning-parser-201895.json) · [复现入口](../tools/task_qwen3_reasoning_parser/run.sh) | 两条原始请求通过独立原生 vLLM 对照。任务局部 Jittor adapter 实测后端回退为零，交付入口 run.sh 的 CUDA Graph 重放 8,598 次。默认安装及性能未覆盖。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/infer/demo_vllm_reasoning_parser.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_vllm_reasoning_parser.py) | [限定结果](cuda-evidence/qwen3-reasoning-parser-201834.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `qwen3-reasoning-parser-201895` | Qwen3-8B, 官方非流式数值比较与流式加法请求，显式启用 thinking, BF16，单张 RTX 4090, Swift ff512877，vLLM 0.11.0，Jittor 77f8514f7 | 独立原生 PyTorch 2.8.0 与 vLLM 0.11.0；核对最终答案、推理通道和结束语义 | 功能与任务质量通过；无状态推理，训练恢复不适用；性能未测; 限该单卡配方和任务局部版本，默认安装及其他配置未验证 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `qwen3-reasoning-parser-201895` | 新仓 run.sh 原样运行官方脚本；复现入口和依赖准备见证据页 | 两条原始请求通过，退出码 0，算子后端回退 0，CUDA Graph 重放 8,598 次; [批次摘要](#adaptation-execution-qwen3-reasoning-parser-201895) |

<a id="adaptation-execution-qwen3-reasoning-parser-201895"></a>

### 选定适配批次：qwen3-reasoning-parser-201895

实际选定结果：两条原始请求通过，退出码 0，算子后端回退 0，CUDA Graph 重放 8,598 次. 功能与任务质量通过；无状态推理，训练恢复不适用；性能未测.

配置：Qwen3-8B; 官方非流式数值比较与流式加法请求，显式启用 thinking; BF16，单张 RTX 4090; Swift ff512877，vLLM 0.11.0，Jittor 77f8514f7.

对照与容差：独立原生 PyTorch 2.8.0 与 vLLM 0.11.0；核对最终答案、推理通道和结束语义.

实际工具 / 命令边界：新仓 run.sh 原样运行官方脚本；复现入口和依赖准备见证据页.

限制：限该单卡配方和任务局部版本，默认安装及其他配置未验证.

[本地限定证据](cuda-evidence/qwen3-reasoning-parser-201895.json). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-train-multimodal-audio-sh"></a>

## 音频模型微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/audio.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-Audio-7B-Instruct BF16 LoRA、单张 RTX 4090、AISHELL-1 validation | 已验证 · 1 配置 | [单卡训练证据](cuda-evidence/aishell-audio-sft-200465-200735.md) | 验收 1,241 步训练、143 条最终评估样本与完整检查点。独立参数级数值对照未测。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/train/multimodal/audio.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/audio.sh) | [限定结果](cuda-evidence/aishell-audio-sft-200465-200735.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-Audio-7B-Instruct BF16; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-multimodal-audio-sh) |

<a id="examples-train-multimodal-caption-sh"></a>

## 图像描述微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/caption.sh)

<a id="history-examples-train-multimodal-caption-sh"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| 昇腾 | [`examples/train/multimodal/caption.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/caption.sh) | `Qwen/Qwen2.5-VL-7B-Instruct` | COCO 图像描述，BF16 LoRA 两次更新与检查点回读。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-VL-7B-Instruct BF16 LoRA、单张 RTX 4090、COCO 2014 图像描述 | 已验证 · 1 配置 | [单卡训练证据](cuda-evidence/coco-caption-sft-200507-200716.md) | 验收 1,245 步训练、最终评估与完整检查点。独立参数级数值对照未测。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/train/multimodal/caption.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/caption.sh) | [限定结果](cuda-evidence/coco-caption-sft-200507-200716.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-VL-7B-Instruct BF16; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-multimodal-caption-sh) |

<a id="examples-train-multimodal-grounding-sh"></a>

## 视觉定位微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/grounding.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-VL-7B-Instruct BF16 LoRA、单张 RTX 4090、COCO 视觉定位 | 已验证 · 1 配置 | [单卡训练证据](cuda-evidence/coco-grounding-sft-201264-201650.md) | 验收 1,238 步训练、200 条最终评估样本与完整检查点。独立参数级数值对照未测。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/train/multimodal/grounding.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/grounding.sh) | [限定结果](cuda-evidence/coco-grounding-sft-201264-201650.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-VL-7B-Instruct BF16; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-multimodal-grounding-sh) |

<a id="examples-train-multimodal-ocr-sh"></a>

## 文字识别微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/ocr.sh)

<a id="history-examples-train-multimodal-ocr-sh"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| 昇腾 | [`examples/train/multimodal/ocr.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/ocr.sh) | `Qwen/Qwen2.5-VL-7B-Instruct` | 手写 LaTeX 识别，3 条训练、1 条验证。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-VL-7B-Instruct BF16 LoRA、单张 RTX 4090、手写 LaTeX OCR | 已验证 · 1 配置 | [单卡训练证据](cuda-evidence/latex-ocr-sft-200466-200714.md) | 验收 1,250 步训练、最终评估与完整检查点。独立参数级数值对照未测。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/train/multimodal/ocr.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/ocr.sh) | [限定结果](cuda-evidence/latex-ocr-sft-200466-200714.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-VL-7B-Instruct BF16; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-multimodal-ocr-sh) |

<a id="examples-train-multimodal-video-sh"></a>

## 视频理解微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/video.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-VL-7B-Instruct BF16 LoRA、两张 RTX 4090、VideoChatGPT、ZeRO-2 | 已验证 · 1 配置 | [双卡训练证据](cuda-evidence/videochatgpt-sft-200387-200715.md) | 验收 199 步训练、最终评估与完整检查点。独立参数级数值对照未测。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/train/multimodal/video.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/video.sh) | [限定结果](cuda-evidence/videochatgpt-sft-200387-200715.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-VL-7B-Instruct BF16; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-multimodal-video-sh) |

<a id="examples-train-full-dft-sh"></a>

## DFT 动态微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full/dft.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-full-dft-sh)<br>[另行适配批次: dft-qwen-four-step](#adaptation-execution-dft-qwen-four-step) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


| 选定 CUDA 运行 |
|---|
| [本地 Qwen2-0.5B 的四步 BF16 更新](cuda-evidence/boft-dft-four-step-188171-74.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `dft-qwen-four-step` | Qwen2-0.5B, 公开 Swift full SFT、enable_dft_loss=True、四步优化器更新, BF16, Swift ff512877；实跑 core/compat 版本待公开 | 四次 DFT 分支最大差 5.22e-8；四次非零梯度，checkpoint-4 独立重载；原容差待公开 | L1/L2/L3 限定适配；L4 未验证; 未覆盖原 Math-1.5B/Numina/80GB 配方或多卡 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `dft-qwen-four-step` | 任务局部严格 pytest；原 nodeid 与完整 CLI 待公开 | JUnit 1 通过、0 失败、0 跳过；fallback 0; [批次摘要](#adaptation-execution-dft-qwen-four-step) |

<a id="adaptation-execution-dft-qwen-four-step"></a>

### 选定适配批次：dft-qwen-four-step

实际选定结果：JUnit 1 通过、0 失败、0 跳过；fallback 0. L1/L2/L3 限定适配；L4 未验证.

配置：Qwen2-0.5B; 公开 Swift full SFT、enable_dft_loss=True、四步优化器更新; BF16; Swift ff512877；实跑 core/compat 版本待公开.

对照与容差：四次 DFT 分支最大差 5.22e-8；四次非零梯度，checkpoint-4 独立重载；原容差待公开.

实际工具 / 命令边界：任务局部严格 pytest；原 nodeid 与完整 CLI 待公开.

限制：未覆盖原 Math-1.5B/Numina/80GB 配方或多卡.

[已公开批次报告](https://api.github.com/repos/JittorEcosystem/jittor-ms-swift/git/blobs/c83a8448128feecbdf2d4e7034a7da4b1c7589ec). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-train-multimodal-rlhf-kto-sh"></a>

## 多模态 KTO 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/kto.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-optimizer-muon-sh"></a>

## Muon 优化器训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/optimizer/muon.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-optimizer-muon-sh); 批次明细待补 | 选定配置按其证据所登记的 Jittor/compat/Swift 版本通过；仅覆盖登记范围，不表示整套 L1–L4 或集成包全量通过。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-optimizer-muon-sh) |

<a id="examples-train-optimizer-muonclip-sh"></a>

## MuonClip 优化器训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/optimizer/muonclip.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-optimizer-muonclip-sh); 批次明细待补 | 选定配置按其证据所登记的 Jittor/compat/Swift 版本通过；仅覆盖登记范围，不表示整套 L1–L4 或集成包全量通过。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-optimizer-muonclip-sh); 批次明细待补 | 历史复用需按本仓重新核验。 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-optimizer-muonclip-sh) |

<a id="examples-train-tuners-adalora"></a>

## AdaLoRA 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/adalora)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-1.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-adalora); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-1.5B; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-adalora) |

<a id="examples-train-tuners-adapter"></a>

## adapter 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/adapter)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 历史通过 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-adapter)<br>[另行适配批次: adapter-qwen-downstream](#adaptation-execution-adapter-qwen-downstream) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `adapter-qwen-downstream` | Qwen2-0.5B, 本地 Adapter 激活、保存和独立 CUDA 重载；输入数据需另备, FP32, Swift ff512877 / 4.5.2；Jittor 2.0.2；实跑 core/compat 源码身份见旧版公开记录 | 同一适配器保存与独立 CUDA 重载；allclose(atol=rtol=1e-5) | L1/L3 限定下游回归；独立数值参考和性能未验证; 未直接运行未修改的上游 Adapter/LLaMAPro 全套测试；不增加正式目录完成数 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `adapter-qwen-downstream` | tests/test_adapter_tuner_cuda_integration.py::test_qwen2_adapter_activation_and_saved_state_reuse；原启动工具 bash run_activation_cuda.sh；完整环境变量与原命令待公开 | 8 次独立运行各 1 通过、0 失败、0 跳过；fallback 0; [批次摘要](#adaptation-execution-adapter-qwen-downstream) |

<a id="adaptation-execution-adapter-qwen-downstream"></a>

### 选定适配批次：adapter-qwen-downstream

实际选定结果：8 次独立运行各 1 通过、0 失败、0 跳过；fallback 0. L1/L3 限定下游回归；独立数值参考和性能未验证.

配置：Qwen2-0.5B; 本地 Adapter 激活、保存和独立 CUDA 重载；输入数据需另备; FP32; Swift ff512877 / 4.5.2；Jittor 2.0.2；实跑 core/compat 源码身份见旧版公开记录.

对照与容差：同一适配器保存与独立 CUDA 重载；allclose(atol=rtol=1e-5).

实际工具 / 命令边界：tests/test_adapter_tuner_cuda_integration.py::test_qwen2_adapter_activation_and_saved_state_reuse；原启动工具 bash run_activation_cuda.sh；完整环境变量与原命令待公开.

限制：未直接运行未修改的上游 Adapter/LLaMAPro 全套测试；不增加正式目录完成数.

[已公开批次报告](https://api.github.com/repos/JittorEcosystem/jittor-ms-swift/git/blobs/79d439042d47f287ce84f7eb473b93dcfc98d615). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-train-tuners-boft"></a>

## boft 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/boft)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 历史通过 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-boft); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | 配置待补; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-boft) |

<a id="examples-train-tuners-bone"></a>

## bone 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/bone)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-bone); 批次明细待补 | 选定配置按其证据所登记的 Jittor/compat/Swift 版本通过；仅覆盖登记范围，不表示整套 L1–L4 或集成包全量通过。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-bone) |

<a id="examples-train-tuners-dora"></a>

## DoRA 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/dora)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | synthetic tiny Llama FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-dora); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | synthetic tiny Llama FP32; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-dora) |

<a id="examples-train-tuners-galore"></a>

## GaLore 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/galore)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B FP32; 源码版本见固定旧版记录 | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-galore); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-galore); 批次明细待补 | 历史复用需按本仓重新核验。 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-galore) |

<a id="examples-train-tuners-lisa"></a>

## lisa 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lisa)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-lisa); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-lisa) |

<a id="examples-train-tuners-llamapro"></a>

## llamapro 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/llamapro)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-llamapro); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-llamapro) |

<a id="examples-train-tuners-longlora"></a>

## longlora 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/longlora)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-tuners-lora-ga"></a>

## lora-ga 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lora-ga)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-lora-ga); 批次明细待补 | 选定配置按其证据所登记的 Jittor/compat/Swift 版本通过；仅覆盖登记范围，不表示整套 L1–L4 或集成包全量通过。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-lora-ga) |

<a id="examples-train-tuners-neftune"></a>

## neftune 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/neftune)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 历史通过 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-neftune); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | 配置待补; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-neftune) |

<a id="examples-train-tuners-olora"></a>

## olora 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/olora)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定旧版记录中的选定配置; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-olora); 批次明细待补 | 选定配置按其证据所登记的 Jittor/compat/Swift 版本通过；仅覆盖登记范围，不表示整套 L1–L4 或集成包全量通过。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | 配置待补; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-olora) |

<a id="examples-train-tuners-pissa"></a>

## pissa 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/pissa)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定旧版记录中的选定配置; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-pissa); 批次明细待补 | 选定配置按其证据所登记的 Jittor/compat/Swift 版本通过；仅覆盖登记范围，不表示整套 L1–L4 或集成包全量通过。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | 配置待补; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-pissa) |

<a id="examples-train-tuners-reft"></a>

## reft 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/reft)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-7B-Instruct BF16、单张 RTX 4090、28 层 rank-4 LoReFT 干预、eager attention | 已验证 · 1 配置 | [完整轮次回执](cuda-evidence/reft-201194.md) · [续训回执](cuda-evidence/reft-resume-214806.md) · [复现入口](../tools/task_reft_cuda/run.sh) | 补丁栈通过 63 次更新、独立 adapter 重载及第 1 步状态精确恢复。续训 loss 通过 PyTorch 对照阈值。同后端严格诊断和未打补丁的默认栈仍待解决。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/train/tuners/reft/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/reft/train.sh) | [限定结果](cuda-evidence/reft-201194.md) |
| [`examples/train/tuners/reft/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/reft/train.sh) | [限定结果](cuda-evidence/reft-resume-214806.md) |
| [`examples/train/tuners/reft/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/reft/train.sh) | [限定结果](cuda-evidence/reft-qwen25-eager-200571.md) |
<a id="examples-train-tuners-unsloth"></a>

## unsloth 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/unsloth)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-7B-Instruct BF16 LoRA、1,000 条数据、单张 RTX 4090 | 已验证 · 1 配置 | [官方 Unsloth 对照](cuda-evidence/unsloth-official-231655.md) | 首步使用固定输入对照 PyTorch。完整训练完成 63 步，LoRA 权重有非零更新，后端回退为 0。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `unsloth-official-231655` | Qwen2.5-7B-Instruct, swift/self-cognition 1,000 条，LoRA rank 8，梯度累积 16，训练 1 个 epoch, BF16, Swift ff512877；Unsloth 2026.8.20；Unsloth Zoo 2026.11.13；单张 RTX 4090 | 16 个相同 microbatch 的 loss 为 3.14469 和 3.12559，逐批 loss 最大绝对差 0.00256 | CUDA 训练、固定输入对照、优化器更新和官方训练工作流通过; 覆盖所记录的 eager BF16 稠密 LoRA 配置，量化、MoE 和 Inductor 未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `unsloth-official-231655` | 官方 Unsloth train.sh，经任务局部兼容环境运行 | 两端均完成 63 步与 epoch 1.0；Jittor loss 有限、梯度非零、LoRA 权重更新、后端回退 0; [批次摘要](#adaptation-execution-unsloth-official-231655) |

<a id="adaptation-execution-unsloth-official-231655"></a>

### 选定适配批次：unsloth-official-231655

实际选定结果：两端均完成 63 步与 epoch 1.0；Jittor loss 有限、梯度非零、LoRA 权重更新、后端回退 0. CUDA 训练、固定输入对照、优化器更新和官方训练工作流通过.

配置：Qwen2.5-7B-Instruct; swift/self-cognition 1,000 条，LoRA rank 8，梯度累积 16，训练 1 个 epoch; BF16; Swift ff512877；Unsloth 2026.8.20；Unsloth Zoo 2026.11.13；单张 RTX 4090.

对照与容差：16 个相同 microbatch 的 loss 为 3.14469 和 3.12559，逐批 loss 最大绝对差 0.00256.

实际工具 / 命令边界：官方 Unsloth train.sh，经任务局部兼容环境运行.

限制：覆盖所记录的 eager BF16 稠密 LoRA 配置，量化、MoE 和 Inductor 未验收.

[本地限定证据](cuda-evidence/unsloth-official-231655.md). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-train-grpo-internal-gspo-sh"></a>

## GSPO 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/gspo.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-grpo-internal-rloo-sh"></a>

## RLOO 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/rloo.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-grpo-internal-reinforce-plus-plus-sh"></a>

## REINFORCE++ 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/reinforce_plus_plus.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-grpo-internal-sapo-sh"></a>

## SAPO 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/sapo.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-grpo-internal-fipo-sh"></a>

## FIPO 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/fipo.sh)


<a id="cuda-4090-examples-train-grpo-internal-fipo-sh"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/train/grpo/internal/fipo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/fipo.sh) | 运行时长资源不足 | 官方配方对约 7.24 万条 NuminaMath-TIR 做一轮训练，单卡 rollout，两卡序列并行，生成上限 4096。按每题 8 个候选计算，单卡 rollout 需在 48 小时内持续生成约 3.35 个候选/秒，还要留出训练、保存和动态重采样时间。按现有吞吐证据预估超预算，未提交运行。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-grpo-internal-chord-sh"></a>

## CHORD 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/chord.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-grpo-internal-real-sh"></a>

## REAL 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/real.sh)


<a id="cuda-4090-examples-train-grpo-internal-real-sh"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/train/grpo/internal/real.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/real.sh) | 运行时长资源不足 | 完整官方训练为 2500 步。RTX 4090 三卡实测约 2.7 分钟/步，预计仍需约 103 小时有效训练，超出 48 小时预算。见 [REAL 实测与暂停记录](cuda-evidence/real-4090-run.md)。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-all-to-all"></a>

## All-to-all 并行训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/all_to_all)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-multi-gpu"></a>

## 多卡分布式训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-gpu)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-multi-gpu); 批次明细待补 | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [旧版选定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-multi-gpu); 批次明细待补 | 历史复用需按本仓重新核验。 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅保留旧版限定记录；不外推当前默认版本 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-multi-gpu) |

<a id="examples-train-multi-node"></a>

## 多机分布式训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node)


<a id="cuda-4090-examples-train-multi-node"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/train/multi-node/accelerate/train_node1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/accelerate/train_node1.sh) | 多机资源待确认 | 2 节点 × 4 卡，需确认联合分配和节点间通信。 |
| [`examples/train/multi-node/accelerate/train_node2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/accelerate/train_node2.sh) | 多机资源待确认 | 2 节点 × 4 卡，需确认联合分配和节点间通信。 |
| [`examples/train/multi-node/deepspeed/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/deepspeed/train.sh) | 多机资源待确认 | 原 hostfile 配置 2 节点 × 2 卡，需确认联合分配和节点间通信。 |
| [`examples/train/multi-node/dlc/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/dlc/train.sh) | 硬件资源不足 | Qwen2.5-7B-Instruct BF16 全参 ZeRO-2，无卸载。8 卡时，每卡完整低精度权重加 FP32 主权重和 Adam 矩分片就约 24.8 GiB，还未计梯度。 |
| [`examples/train/multi-node/swift/train_node1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/swift/train_node1.sh) | 硬件资源不足 | Qwen2.5-7B-Instruct BF16 全参 ZeRO-2，无卸载。8 卡时，每卡完整低精度权重加 FP32 主权重和 Adam 矩分片就约 24.8 GiB，还未计梯度。 |
| [`examples/train/multi-node/swift/train_node2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/swift/train_node2.sh) | 硬件资源不足 | Qwen2.5-7B-Instruct BF16 全参 ZeRO-2，无卸载。8 卡时，每卡完整低精度权重加 FP32 主权重和 Adam 矩分片就约 24.8 GiB，还未计梯度。 |
| [`examples/train/multi-node/torchrun/train_node1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/torchrun/train_node1.sh) | 硬件资源不足 | Qwen2.5-7B-Instruct BF16 全参 ZeRO-2，无卸载。8 卡时，每卡完整低精度权重加 FP32 主权重和 Adam 矩分片就约 24.8 GiB，还未计梯度。 |
| [`examples/train/multi-node/torchrun/train_node2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/torchrun/train_node2.sh) | 硬件资源不足 | Qwen2.5-7B-Instruct BF16 全参 ZeRO-2，无卸载。8 卡时，每卡完整低精度权重加 FP32 主权重和 Adam 矩分片就约 24.8 GiB，还未计梯度。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-sequence-parallel"></a>

## 序列并行训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/sequence_parallel)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron"></a>

## Megatron 监督微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron)


<a id="cuda-4090-examples-megatron"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/megatron/multi-node/node1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multi-node/node1.sh) | 硬件资源不足 | Qwen2.5-14B Megatron 全参 Adam，无卸载。即使梯度按 BF16 计，权重、梯度、FP32 主权重及优化器矩合计至少约 209 GiB。 |
| [`examples/megatron/multi-node/node2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multi-node/node2.sh) | 硬件资源不足 | Qwen2.5-14B Megatron 全参 Adam，无卸载。即使梯度按 BF16 计，权重、梯度、FP32 主权重及优化器矩合计至少约 209 GiB。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-dense"></a>

## Megatron 稠密模型训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/dense)


<a id="cuda-4090-examples-megatron-dense"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/megatron/dense/72b_offload.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/dense/72b_offload.sh) | 硬件资源不足 | Qwen2.5-72B 全参。CPU 接管优化器状态，GPU 仍持有 BF16 权重和梯度缓冲。即使都按 2 字节计也约 268 GiB。 |
| [`examples/megatron/dense/qwen3_32b.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/dense/qwen3_32b.sh) | 硬件资源不足 | Qwen3-32B Megatron 全参训练，默认 Adam，无优化器卸载。仅两份 FP32 Adam 矩约 238 GiB，超过 8 卡总显存。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-embedding"></a>

## Megatron 向量嵌入训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/embedding)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-export"></a>

## Megatron 权重转换

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/export)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-fp8"></a>

## Megatron FP8 训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8)


<a id="cuda-4090-examples-megatron-fp8"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/megatron/fp8/benchmark.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8/benchmark.sh) | 硬件资源不足 | Transformer Engine 的 FP8 blockwise 配方要求 Hopper 或更新架构。 |
| [`examples/megatron/fp8/llm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8/llm.sh) | 硬件资源不足 | Transformer Engine 的 FP8 blockwise 配方要求 Hopper 或更新架构。 |
| [`examples/megatron/fp8/lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8/lora.sh) | 硬件资源不足 | Transformer Engine 的 FP8 blockwise 配方要求 Hopper 或更新架构。 |
| [`examples/megatron/fp8/quant.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8/quant.sh) | 硬件资源不足 | Transformer Engine 的 FP8 blockwise 配方要求 Hopper 或更新架构。 |
| [`examples/megatron/fp8/vlm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8/vlm.sh) | 硬件资源不足 | Transformer Engine 的 FP8 blockwise 配方要求 Hopper 或更新架构。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-grpo"></a>

## Megatron GRPO 强化学习

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-lora"></a>

## Megatron LoRA 微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/lora)


<a id="cuda-4090-examples-megatron-lora"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/megatron/lora/mtp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/lora/mtp.sh) | 硬件资源不足 | [GLM-4.5-Air](https://huggingface.co/zai-org/GLM-4.5-Air) 共 106B 参数。Megatron LoRA 使用未量化 BF16 底座，权重约 197.4 GiB，已超 8 卡总显存。 |
| [`examples/megatron/lora/qwen3_235b.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/lora/qwen3_235b.sh) | 硬件资源不足 | 235B 未量化权重按 BF16 约 438 GiB。原配方无参数卸载，超过 8 卡合计约 192 GiB。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-mcore-bridge"></a>

## Megatron Bridge 全参及 LoRA 微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/mcore_bridge)


<a id="cuda-4090-examples-megatron-mcore-bridge"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/megatron/mcore_bridge/full/moe.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/mcore_bridge/full/moe.sh) | 硬件资源不足 | Qwen3-30B-A3B-Instruct-2507 Megatron 全参训练，默认 Adam，无优化器卸载。仅两份 FP32 Adam 矩约 224 GiB，超过 8 卡总显存。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-moe"></a>

## Megatron MoE 训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/moe)


<a id="cuda-4090-examples-megatron-moe"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/megatron/moe/deepseek_v3.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/moe/deepseek_v3.sh) | 硬件资源不足 | Moonlight-16B-A3B Megatron 全参 Adam，无卸载。即使梯度按 BF16 计，权重、梯度、FP32 主权重及优化器矩合计至少约 238 GiB。 |
| [`examples/megatron/moe/qwen3_moe.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/moe/qwen3_moe.sh) | 硬件资源不足 | Qwen3-30B-A3B-Base Megatron 全参训练，默认 Adam，无优化器卸载。仅两份 FP32 Adam 矩约 224 GiB，超过 8 卡总显存。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-multimodal"></a>

## Megatron 多模态训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multimodal)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-reranker"></a>

## Megatron 重排序训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/reranker)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-seq-cls"></a>

## Megatron 序列分类训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/seq_cls)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-rlhf-dpo"></a>

## Megatron DPO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/dpo)


<a id="cuda-4090-examples-megatron-rlhf-dpo"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/megatron/multimodal/moe/full_dpo_offload.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multimodal/moe/full_dpo_offload.sh) | 硬件资源不足 | InternVL3.5-30B 全参 DPO 同时加载策略和参考模型，视觉与对齐层冻结。未卸载的语言模型 Adam 状态加上策略、梯度缓冲及独立参考权重，超过 8 卡预算。 |
| [`examples/megatron/rlhf/dpo/moe.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/dpo/moe.sh) | 硬件资源不足 | Qwen3-30B 全参 DPO。训练权重、FP32 梯度缓冲及独立参考权重约 224 GiB，即使优化器全部卸载也超限。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-rlhf-gkd"></a>

## Megatron GKD 知识蒸馏

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/gkd)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-rlhf-kto"></a>

## Megatron KTO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/kto)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-rlhf-rm"></a>

## Megatron 奖励模型训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/rm)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-ray-gkd"></a>

## Ray 调度的 Megatron GKD 蒸馏

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/gkd)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-ray-grpo"></a>

## Ray 调度的 Megatron GRPO 训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/grpo)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-pretrain-sh"></a>

## Megatron 预训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/pretrain.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-base-to-chat-sh"></a>

## Megatron 对话微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/base_to_chat.sh)


<a id="cuda-4090-examples-megatron-base-to-chat-sh"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/megatron/base_to_chat.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/base_to_chat.sh) | 硬件资源不足 | Qwen2.5-14B Megatron 全参 Adam，无卸载。即使梯度按 BF16 计，权重、梯度、FP32 主权重及优化器矩合计至少约 209 GiB。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-long-text-sh"></a>

## Megatron 长上下文训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/long_text.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-muon-sh"></a>

## Megatron Muon 优化

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/muon.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-grpo-sapo-sh"></a>

## Megatron SAPO 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/sapo.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-grpo-real-sh"></a>

## Megatron REAL 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/real.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-notebook-qwen2-5-self-cognition"></a>

## 自我认知微调 Notebook

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-self-cognition)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-3B-Instruct BF16；单张 RTX 4090；实测 Jittor/compat 固定版本 `4b92e2e`；[Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 | [默认安装 CUDA 证据](../support/evidence/self-cognition-qwen25-default-cuda.md) | 四个官方入口均在登记的默认安装版本下通过。两条 94 步 LoRA 训练均有非零更新，各自的 checkpoint 均可重载完成原始推理。参数级 L2 和性能未测。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

[CUDA 诊断证据](cuda-evidence/cuda-follow-up-diagnostics-20261123.md#self-cognition)


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/notebook/qwen2_5-self-cognition/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-self-cognition/sft.sh) | [限定结果](../support/evidence/self-cognition-qwen25-default-cuda.md) |
| [`examples/notebook/qwen2_5-self-cognition/infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-self-cognition/infer.sh) | [限定结果](../support/evidence/self-cognition-qwen25-default-cuda.md) |
| [`examples/notebook/qwen2_5-self-cognition/self-cognition-sft.ipynb`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-self-cognition/self-cognition-sft.ipynb) | [限定结果](../support/evidence/self-cognition-qwen25-default-cuda.md) |
| [`examples/notebook/qwen2_5-self-cognition/infer.ipynb`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-self-cognition/infer.ipynb) | [限定结果](../support/evidence/self-cognition-qwen25-default-cuda.md) |
<a id="examples-notebook-qwen2-5-vl-grounding"></a>

## 视觉定位 Notebook

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-vl-grounding)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-VL-7B-Instruct BF16; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 1 配置 | [训练与独立重载验收](cuda-evidence/grounding-notebook-training-cuda.md) · [原公开 adapter 推理验收](cuda-evidence/grounding-notebook-cuda.md) | 各阶段单张 RTX 4090。原训练完成 124 步，独立进程重载最终 adapter，完成验证集 20 条推理和绘框。原公开 adapter 另有验收证据。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-notebook-qwen2vl-ocr"></a>

## 文字识别 Notebook

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2vl-ocr)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-VL-2B-Instruct BF16; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 1 配置 | [文字识别 Notebook CUDA 验收证据](cuda-evidence/ocr-notebook-cuda.md) | 训练和推理分别使用单张 RTX 4090。完成原 LaTeX OCR 划分的一轮训练，独立进程重载最终检查点并完成 Notebook 十条预测。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/notebook/qwen2vl-ocr/ocr-sft.ipynb`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2vl-ocr/ocr-sft.ipynb) | [已验证](cuda-evidence/ocr-notebook-cuda.md) |
| [`examples/notebook/qwen2vl-ocr/infer.ipynb`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2vl-ocr/infer.ipynb) | [已验证](cuda-evidence/ocr-notebook-cuda.md) |
<a id="examples-megatron-benchmark"></a>

## Megatron 训练测速

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/benchmark)


<a id="cuda-4090-examples-megatron-benchmark"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/megatron/benchmark/deepspeed.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/benchmark/deepspeed.sh) | 硬件资源不足 | Qwen2.5-14B BF16 全参 ZeRO-2，无卸载。8 卡时，每卡完整低精度权重加 FP32 主权重和 Adam 矩分片就约 45.6 GiB，还未计梯度。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-deepseek-ocr"></a>

## DeepSeek-OCR 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_ocr)

<a id="history-examples-models-deepseek-ocr"></a>

### 历史配对场景

[范围与计数](#representative-history)

| 设备 | 选定脚本 | 模型或配置 | 实测范围 |
|---|---|---|---|
| 昇腾 | [`examples/models/deepseek_ocr/infer.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_ocr/infer.py) | `deepseek-ai/DeepSeek-OCR` | 一张图，普通与流式推理分别上限 16 个 token。 |
| 昇腾 | [`examples/models/deepseek_ocr/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_ocr/train.sh) | `deepseek-ai/DeepSeek-OCR` | 手写识别 LoRA，3 条训练、1 条验证、两次更新。 |

### 设备验证记录

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | DeepSeek-OCR BF16; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 1 配置 | [DeepSeek-OCR CUDA 验收证据](cuda-evidence/deepseek-ocr-official-cuda.md) | 覆盖记录中的训练及底模推理配置。训练完成 1,249 次更新和 25 次评估。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | DeepSeek-OCR BF16; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-models-deepseek-ocr) |

<a id="examples-models-deepseek-vl2"></a>

## DeepSeek-VL2 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_vl2)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | DeepSeek-VL2 Tiny BF16; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 1 配置 | [DeepSeek-VL2 CUDA 验收证据](cuda-evidence/deepseek-vl2-official-cuda.md) | 单张 RTX 4090，官方 LaTeX OCR 手写子集 LoRA 配置。三步原生对照、完整训练与独立重载通过。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/models/deepseek_vl2/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_vl2/train.sh) | [已验证](cuda-evidence/deepseek-vl2-official-cuda.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `deepseek-vl2-official-cuda` | deepseek-ai/deepseek-vl2-tiny, 官方 LaTeX OCR 手写子集，训练 19,987 条、评估 13 条, 单张 RTX 4090，BF16 LoRA, Swift ff512877，Transformers 4.41.2，PEFT 0.11.1，任务局部 Jittor 2.0.2 | 独立 PyTorch CUDA 三步对照，48 个微批次输入摘要一致 | 训练流程、短程数值对照、评估和产物重载; 候选在训练线程顺序整理批次，覆盖登记的单卡训练配置 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `deepseek-vl2-official-cuda` | 固定版本 train.sh、逐步数值对照和独立进程重载 | 完成 1,249 次更新，最终 checkpoint 重载生成 8 条图文预测; [批次摘要](#adaptation-execution-deepseek-vl2-official-cuda) |

<a id="adaptation-execution-deepseek-vl2-official-cuda"></a>

### 选定适配批次：deepseek-vl2-official-cuda

实际选定结果：完成 1,249 次更新，最终 checkpoint 重载生成 8 条图文预测. 训练流程、短程数值对照、评估和产物重载.

配置：deepseek-ai/deepseek-vl2-tiny; 官方 LaTeX OCR 手写子集，训练 19,987 条、评估 13 条; 单张 RTX 4090，BF16 LoRA; Swift ff512877，Transformers 4.41.2，PEFT 0.11.1，任务局部 Jittor 2.0.2.

对照与容差：独立 PyTorch CUDA 三步对照，48 个微批次输入摘要一致.

实际工具 / 命令边界：固定版本 train.sh、逐步数值对照和独立进程重载.

限制：候选在训练线程顺序整理批次，覆盖登记的单卡训练配置.

[本地限定证据](cuda-evidence/deepseek-vl2-official-cuda.json). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-models-gemma4"></a>

## Gemma 4 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gemma4)


<a id="cuda-4090-examples-models-gemma4"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/models/gemma4/diffusion_gemma.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gemma4/diffusion_gemma.sh) | 硬件资源不足 | [DiffusionGemma](https://huggingface.co/google/diffusiongemma-26B-A4B-it)共 25.2B 参数。ZeRO-2 在每卡保留完整 BF16 底座，约 46.9 GiB/卡。 |
| [`examples/models/gemma4/gemma4_unified.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gemma4/gemma4_unified.sh) | 硬件资源不足 | Gemma 4 Unified 约 11.95B 参数，音视频输入使用轻量投影。原 Megatron 全参 Adam 配方无卸载，FP32 梯度缓冲、主权重、Adam 矩和 BF16 权重合计约 200 GiB。 |
| [`examples/models/gemma4/mcore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gemma4/mcore.sh) | 硬件资源不足 | Gemma 4 26B A4B 约 25.2B 总参数。冻结约 0.55B 的视觉编码器后，语言模型仍进行全参 Adam 更新，无卸载，仅两份 FP32 优化器矩和 BF16 权重就超过八卡预算。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-glm-4-6v"></a>

## GLM-4.6V 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/glm-4.6v)


<a id="cuda-4090-examples-models-glm-4-6v"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/models/glm-4.6v/mcore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/glm-4.6v/mcore.sh) | 硬件资源不足 | [GLM-4.6V](https://huggingface.co/zai-org/GLM-4.6V) 共 106B 参数。Megatron LoRA 使用未量化 BF16 底座，权重约 197.4 GiB，已超 8 卡总显存。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-gpt-oss"></a>

## GPT-OSS 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gpt_oss)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-hunyuan-ocr"></a>

## Hunyuan-OCR 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/hunyuan_ocr)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | HunyuanOCR BF16 LoRA、LaTeX OCR 手写子集、单张 RTX 4090；[Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 1 配置 | [单卡训练证据](cuda-evidence/hunyuan-ocr-216655.md) | 官方配置完成 1,250 次更新、25 次评估并保存末次 checkpoint，fallback 为 0。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/models/hunyuan_ocr/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/hunyuan_ocr/train.sh) | [已验证](cuda-evidence/hunyuan-ocr-216655.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `hunyuan-ocr-216655` | Tencent-Hunyuan/HunyuanOCR, 官方 LaTeX OCR 手写子集，训练 19,987 条、评估 13 条，4 个 worker, 单张 RTX 4090，BF16 LoRA, Swift ff512877、Transformers 82a06db、Jittor 2.0.2 与任务兼容补丁 | 独立 PyTorch 复现相同训练配方，最终 eval loss 分别为 0.231417 和 0.177356 | 选定配置的训练流程、任务指标、多步更新和保存; 覆盖所列单卡配置。逐 LoRA 张量梯度值和独立进程恢复未测 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `hunyuan-ocr-216655` | 通过 Hunyuan-OCR 复现入口调用固定版本的 train.sh | 完成 1,250 次更新、25 次评估和末次 checkpoint 保存，fallback 为 0; [批次摘要](#adaptation-execution-hunyuan-ocr-216655) |

<a id="adaptation-execution-hunyuan-ocr-216655"></a>

### 选定适配批次：hunyuan-ocr-216655

实际选定结果：完成 1,250 次更新、25 次评估和末次 checkpoint 保存，fallback 为 0. 选定配置的训练流程、任务指标、多步更新和保存.

配置：Tencent-Hunyuan/HunyuanOCR; 官方 LaTeX OCR 手写子集，训练 19,987 条、评估 13 条，4 个 worker; 单张 RTX 4090，BF16 LoRA; Swift ff512877、Transformers 82a06db、Jittor 2.0.2 与任务兼容补丁.

对照与容差：独立 PyTorch 复现相同训练配方，最终 eval loss 分别为 0.231417 和 0.177356.

实际工具 / 命令边界：通过 Hunyuan-OCR 复现入口调用固定版本的 train.sh.

限制：覆盖所列单卡配置。逐 LoRA 张量梯度值和独立进程恢复未测.

[本地限定证据](cuda-evidence/hunyuan-ocr-216655.json). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-models-internvl3"></a>

## InternVL3 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/internvl3)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | InternVL3-8B BF16; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 1 配置 | [训练和重载证据](cuda-evidence/internvl3-8b-training.md) | 选定配置按其证据所登记的 Jittor/compat/Swift 版本通过；仅覆盖登记范围，不表示整套 L1–L4 或集成包全量通过。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-keye"></a>

## Keye 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/keye)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-llama4"></a>

## Llama 4 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/llama4)


<a id="cuda-4090-examples-models-llama4"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/models/llama4/mcore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/llama4/mcore.sh) | 硬件资源不足 | Llama 4 Scout LoRA 的底座仍须加载约 109B 总参数。原 Megatron 配方无参数卸载或量化，BF16 权重约 203 GiB。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-minicpmv"></a>

## MiniCPM-V 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/minicpmv)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | MiniCPM-V-4.6 BF16; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 1 配置 | [MiniCPM-V CUDA 验收证据](cuda-evidence/minicpmv-official-cuda.md) | 单张 RTX 4090，官方 BF16 LoRA 配置，1,250 次更新和 25 次评估。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/models/minicpmv/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/minicpmv/train.sh) | [已验证](cuda-evidence/minicpmv-official-cuda.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `minicpmv-official-cuda` | OpenBMB/MiniCPM-V-4.6, 官方 LaTeX OCR 手写子集，训练 19,987 条、评估 13 条, 单张 RTX 4090，BF16 LoRA, Swift ff512877，Transformers 5.7.0，PEFT 0.18.1，任务局部 Jittor 2.0.2 | 独立原生 PyTorch CUDA 同任务整轮训练及 25 次评估 | 单卡训练流程、按步指标对照、评估及 checkpoint 恢复; 第 100 步恢复后使用专用 CUDA 深度卷积，覆盖登记配置 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `minicpmv-official-cuda` | 固定版本 train.sh、运行时审计、按步对照和 checkpoint 校验 | 完成 1,250 次更新和 25 次评估，372 个 LoRA 张量发生有限且非零的变化，后端回退为零; [批次摘要](#adaptation-execution-minicpmv-official-cuda) |

<a id="adaptation-execution-minicpmv-official-cuda"></a>

### 选定适配批次：minicpmv-official-cuda

实际选定结果：完成 1,250 次更新和 25 次评估，372 个 LoRA 张量发生有限且非零的变化，后端回退为零. 单卡训练流程、按步指标对照、评估及 checkpoint 恢复.

配置：OpenBMB/MiniCPM-V-4.6; 官方 LaTeX OCR 手写子集，训练 19,987 条、评估 13 条; 单张 RTX 4090，BF16 LoRA; Swift ff512877，Transformers 5.7.0，PEFT 0.18.1，任务局部 Jittor 2.0.2.

对照与容差：独立原生 PyTorch CUDA 同任务整轮训练及 25 次评估.

实际工具 / 命令边界：固定版本 train.sh、运行时审计、按步对照和 checkpoint 校验.

限制：第 100 步恢复后使用专用 CUDA 深度卷积，覆盖登记配置.

[本地限定证据](cuda-evidence/minicpmv-official-cuda.json). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-models-nemotron"></a>

## Nemotron 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/nemotron)


<a id="cuda-4090-examples-models-nemotron"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/models/nemotron/lora_sft_hf.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/nemotron/lora_sft_hf.sh) | 硬件资源不足 | 30B BF16 LoRA + ZeRO-2。完整权重在每个 rank 复制，每卡仅底座权重约 56 GiB。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-ovis2"></a>

## Ovis2 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/ovis2)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Ovis2.5-2B BF16; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 1 配置 | [Ovis2 CUDA 验收证据](cuda-evidence/ovis2-official-cuda.md) | 单张 RTX 4090，官方 BF16 LoRA 配置，1,250 次更新和 25 次评估。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/models/ovis2/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/ovis2/train.sh) | [已验证](cuda-evidence/ovis2-official-cuda.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `ovis2-official-cuda` | AIDC-AI/Ovis2.5-2B, 官方 LaTeX OCR 手写子集，训练 19,987 条、评估 13 条, 单张 RTX 4090，BF16 LoRA, Swift ff512877，Transformers 4.51.3，任务局部 Jittor 2.0.2 | 独立原生 PyTorch CUDA 同任务整轮训练及 25 次评估 | 单卡训练流程、按步指标对照、评估及 checkpoint 保存; 冻结视觉塔逐图执行，保留原 FlashAttention 与 padding-free 配置 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `ovis2-official-cuda` | 固定版本 train.sh、运行时审计、按步对照和 checkpoint 校验 | 完成 1,250 次更新和 25 次评估，392 个 LoRA 张量发生有限且非零的变化，后端回退为零; [批次摘要](#adaptation-execution-ovis2-official-cuda) |

<a id="adaptation-execution-ovis2-official-cuda"></a>

### 选定适配批次：ovis2-official-cuda

实际选定结果：完成 1,250 次更新和 25 次评估，392 个 LoRA 张量发生有限且非零的变化，后端回退为零. 单卡训练流程、按步指标对照、评估及 checkpoint 保存.

配置：AIDC-AI/Ovis2.5-2B; 官方 LaTeX OCR 手写子集，训练 19,987 条、评估 13 条; 单张 RTX 4090，BF16 LoRA; Swift ff512877，Transformers 4.51.3，任务局部 Jittor 2.0.2.

对照与容差：独立原生 PyTorch CUDA 同任务整轮训练及 25 次评估.

实际工具 / 命令边界：固定版本 train.sh、运行时审计、按步对照和 checkpoint 校验.

限制：冻结视觉塔逐图执行，保留原 FlashAttention 与 padding-free 配置.

[本地限定证据](cuda-evidence/ovis2-official-cuda.json). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-models-paddle-ocr"></a>

## PaddleOCR 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/paddle_ocr)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | PaddleOCR-VL-1.6 BF16 LoRA、LaTeX OCR 手写子集、单张 RTX 4090；[Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 1 配置 | [单卡训练证据](cuda-evidence/paddleocr-vl16-215899.md) | 官方配置完成 125 次更新及三次评估，252 个 LoRA 参数实际更新，fallback 为 0。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/models/paddle_ocr/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/paddle_ocr/train.sh) | [已验证](cuda-evidence/paddleocr-vl16-215899.md) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| `paddleocr-vl16-215899` | PaddleOCR-VL-1.6, 官方 LaTeX OCR 手写子集共 2000 条，使用 padding-free 批次和 4 个 worker, 单张 RTX 4090，BF16 LoRA, Swift ff512877、Transformers 5.2.0、Jittor 2.0.2 与任务兼容补丁 | PyTorch 作业 215005 完成相同配方，最终 eval loss 分别为 0.200090 和 0.200255 | 选定配置的流程、任务质量、多步更新和末次 checkpoint 保存通过; 独立进程恢复和同步性能未测 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| `paddleocr-vl16-215899` | 通过 PaddleOCR 复现入口调用固定版本的 train.sh | 作业 215899 完成 125 次更新和三次评估，fallback 为 0; [批次摘要](#adaptation-execution-paddleocr-vl16-215899) |

<a id="adaptation-execution-paddleocr-vl16-215899"></a>

### 选定适配批次：paddleocr-vl16-215899

实际选定结果：作业 215899 完成 125 次更新和三次评估，fallback 为 0. 选定配置的流程、任务质量、多步更新和末次 checkpoint 保存通过.

配置：PaddleOCR-VL-1.6; 官方 LaTeX OCR 手写子集共 2000 条，使用 padding-free 批次和 4 个 worker; 单张 RTX 4090，BF16 LoRA; Swift ff512877、Transformers 5.2.0、Jittor 2.0.2 与任务兼容补丁.

对照与容差：PyTorch 作业 215005 完成相同配方，最终 eval loss 分别为 0.200090 和 0.200255.

实际工具 / 命令边界：通过 PaddleOCR 复现入口调用固定版本的 train.sh.

限制：独立进程恢复和同步性能未测.

[本地限定证据](cuda-evidence/paddleocr-vl16-215899.json). 原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。

<a id="examples-models-qwen3-5"></a>

## Qwen3.5 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_5)


<a id="cuda-4090-examples-models-qwen3-5"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/models/qwen3_5/fp8.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_5/fp8.sh) | 硬件资源不足 | Transformer Engine 的 FP8 blockwise 配方要求 Hopper 或更新架构。 |
| [`examples/models/qwen3_5/packing.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_5/packing.sh) | 硬件资源不足 | Qwen3.5-35B 全参训练保留 BF16 底座、FP32 梯度缓冲，以及未卸载的约 36% Adam 状态。冻结视觉组件后仍超过 8 卡总显存。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-qwen3-next"></a>

## Qwen3-Next 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_next)


<a id="cuda-4090-examples-models-qwen3-next"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/models/qwen3_next/mcore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_next/mcore.sh) | 原并行配置需调整 | [模型配置](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/config.json)中 48 层、每层 512 个专家，专家权重的 BF16 存储约 144 GiB。原 EP=4、专家 TP=1 时每卡至少 36 GiB，增加数据并行副本不会缩小专家分片。 |
| [`examples/models/qwen3_next/mtp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_next/mtp.sh) | 原并行配置需调整 | [模型配置](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/config.json)中 48 层、每层 512 个专家，专家权重的 BF16 存储约 144 GiB。原 EP=4、专家 TP=1 时每卡至少 36 GiB，增加数据并行副本不会缩小专家分片。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-qwen3-omni"></a>

## Qwen3-Omni 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_omni)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-qwen3-tts"></a>

## Qwen3-TTS 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen3-TTS-12Hz-1.7B-Base BF16; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已验证 · 1 配置 | [Qwen3-TTS CUDA 验收证据](cuda-evidence/qwen3-tts-official-cuda.md) | 双 RTX 4090 完成 103 次 BF16 全参更新和最终检查点合成。音频 codec 另在关闭 cuDNN TF32 的配置下对照。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/models/qwen3_tts/prepare_data.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts/prepare_data.py) | [已验证](cuda-evidence/qwen3-tts-official-cuda.md#audio-encoding) |
| [`examples/models/qwen3_tts/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts/train.sh) | [已验证](cuda-evidence/qwen3-tts-official-cuda.md#full-fine-tuning) |
| [`examples/models/qwen3_tts/infer.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts/infer.py) | [已验证](cuda-evidence/qwen3-tts-official-cuda.md#checkpoint-synthesis) |
已选配置：

| 配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制 |
|---|---|---|---|
| NVIDIA / CUDA | Qwen3-TTS-12Hz-1.7B-Base BF16; 输入与实跑软件身份待补 | 独立对照及容差待补 | 仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收 |

| 配置 | 实际工具 / 命令 | 结果与证据 |
|---|---|---|
| 旧版选定记录 | 实际工具、nodeid 与完整命令待补 | [固定旧版公开章节](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-models-qwen3-tts) |

<a id="examples-models-qwen3-vl"></a>

## Qwen3-VL 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl)


<a id="cuda-4090-examples-models-qwen3-vl"></a>

### RTX 4090 原配置限制

| 官方脚本 | RTX 4090 × ≤8 | 原因 |
|---|---|---|
| [`examples/models/qwen3_vl/mcore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl/mcore.sh) | 硬件资源不足 | 235B 未量化权重按 BF16 约 438 GiB。原配方无参数卸载，超过 8 卡合计约 192 GiB。 |
| [`examples/models/qwen3_vl/mcore_full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl/mcore_full.sh) | 硬件资源不足 | 30B 级 BF16 全参训练，Adam 仅卸载 20%。以 30B 估算，权重加留在 GPU 的两份 FP32 Adam 矩约 235 GiB，超过 8 卡总显存。 |
| [`examples/models/qwen3_vl/transformers.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl/transformers.sh) | 硬件资源不足 | 235B 未量化权重按 BF16 约 438 GiB。原配方无参数卸载，超过 8 卡合计约 192 GiB。 |

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 双 RTX 4090 的 Qwen3-VL-4B mixed 与四 RTX 4090 的 Qwen3-VL-30B-A3B ZeRO-3，BF16 LoRA，候选侧 0 个 DataLoader worker | 部分验证 | [CUDA 验收回执](cuda-evidence/qwen3-vl-training-4090.zh.md) · [复现入口](../tools/task_qwen3_vl_cuda/run.sh) | 分别完成 273 与 625 步、独立 PyTorch 对照及检查点保存。mixed 保留 packing 并关闭异步执行。ZeRO-3 将参数分片存放在主机内存。其余三个脚本、训练恢复及性能待验。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |


已公开的选定入口证据（各自仅限链接中的配置）：

| 官方入口 | 已公开结果 |
|---|---|
| [`examples/models/qwen3_vl/mixed.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl/mixed.sh) | [限定结果](cuda-evidence/qwen3-vl-training-4090.zh.md#mixed) |
| [`examples/models/qwen3_vl/zero3.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl/zero3.sh) | [限定结果](cuda-evidence/qwen3-vl-training-4090.zh.md#zero3) |
<a id="execution-results"></a>

## 执行结果

以下为原始官方 pytest 回执的已核对白名单公开摘录。重跑批次和独立参考不累加到选定节点覆盖数。私有原始日志、机器路径及内部回执哈希不公开。`$CANDIDATE_PY`、`$ORACLE_PY` 分别表示实跑候选/参考解释器，`$EVIDENCE` 表示原输出根，`$LOCAL_WRAPPER` 表示未发布的任务局部包装器。下方命令替换路径根并省略 shell 标准输出重定向，原 CLI 参数不变；需在固定 Swift 源码及对应隔离环境中执行。仓内[运行器](../tools/run_upstream_tests.py)和[测试说明](testing.md)说明公开入口。

[公开脱敏批次索引](../support/public-unit-executions.json)

<a id="execution-cpu-logic-candidate"></a>

### Jittor · cpu-logic-candidate

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 6 | 6 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/utils/test_max_reserved_memory.py::TestMaxReservedMemory::test_missing_memory_api_returns_zero`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_max_reserved_memory.py)
- [`tests/utils/test_max_reserved_memory.py::TestMaxReservedMemory::test_model_parallel_reports_per_device_maximum`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_max_reserved_memory.py)
- [`tests/utils/test_max_reserved_memory.py::TestMaxReservedMemory::test_non_model_parallel_uses_current_device`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_max_reserved_memory.py)
- [`tests/infer/test_infer_engine_limits.py::TestInferEngineLimits::test_caps_requested_tokens_to_available_context`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine_limits.py)
- [`tests/infer/test_infer_engine_limits.py::TestInferEngineLimits::test_rejects_prompt_longer_than_context`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine_limits.py)
- [`tests/infer/test_infer_engine_limits.py::TestInferEngineLimits::test_rejects_prompt_that_leaves_no_generation_space`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine_limits.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/utils/test_max_reserved_memory.py' --node 'tests/infer/test_infer_engine_limits.py' --output "$EVIDENCE/cpu-logic/candidate.json"
```

原任务启动脚本：`run_candidate_cpu_logic.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-cpu-logic-oracle"></a>

### 独立 PyTorch · cpu-logic-oracle

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 6 | 6 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/utils/test_max_reserved_memory.py::TestMaxReservedMemory::test_missing_memory_api_returns_zero`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_max_reserved_memory.py)
- [`tests/utils/test_max_reserved_memory.py::TestMaxReservedMemory::test_model_parallel_reports_per_device_maximum`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_max_reserved_memory.py)
- [`tests/utils/test_max_reserved_memory.py::TestMaxReservedMemory::test_non_model_parallel_uses_current_device`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_max_reserved_memory.py)
- [`tests/infer/test_infer_engine_limits.py::TestInferEngineLimits::test_caps_requested_tokens_to_available_context`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine_limits.py)
- [`tests/infer/test_infer_engine_limits.py::TestInferEngineLimits::test_rejects_prompt_longer_than_context`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine_limits.py)
- [`tests/infer/test_infer_engine_limits.py::TestInferEngineLimits::test_rejects_prompt_that_leaves_no_generation_space`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine_limits.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cpu --node 'tests/utils/test_max_reserved_memory.py' --node 'tests/infer/test_infer_engine_limits.py' --output "$EVIDENCE/cpu-logic/oracle.json"
```

原任务启动脚本：`run_oracle_cpu_logic.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-data-preprocess7-candidate-v1-official"></a>

### Jittor · data-preprocess7-candidate-v1-official

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 7 | 7 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_sft_dataset_encode`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_truncation_max_length`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_data_collator_padding`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_multi_turn_messages`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_tool_message`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_nested_tool_arguments`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_packing_dataset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" "$LOCAL_WRAPPER/run_official_with_pretrain_candidate_resolver.py" --backend jittor --device cpu --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_sft_dataset_encode' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_truncation_max_length' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_data_collator_padding' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_multi_turn_messages' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_tool_message' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_nested_tool_arguments' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_packing_dataset' --output "$EVIDENCE/official.json"
```

原任务启动脚本：`run_candidate_data_preprocess7.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

仓内复现入口（不同于未发布的包装器；不复现其 resolver/observer 行为）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_sft_dataset_encode' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_truncation_max_length' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_data_collator_padding' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_multi_turn_messages' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_tool_message' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_nested_tool_arguments' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_packing_dataset' --output "$EVIDENCE/official.json"
```

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-data-preprocess7-native-v1-junit"></a>

### 独立 PyTorch · data-preprocess7-native-v1-junit

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU | 7 | 7 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 版本未记录; native PyTorch 版本未记录; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_sft_dataset_encode`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_truncation_max_length`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_data_collator_padding`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_multi_turn_messages`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_tool_message`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_nested_tool_arguments`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_packing_dataset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -m pytest -q -s -p pretrain_native_observer "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_sft_dataset_encode" "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_truncation_max_length" "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_data_collator_padding" "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_multi_turn_messages" "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_tool_message" "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_nested_tool_arguments" "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_packing_dataset" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：`run_oracle_data_preprocess7.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Native reference JUnit; setup/call/teardown phases not separately encoded by this JUnit. Not a Jittor acceptance claim.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-full-sft-minimal-candidate-v1-official"></a>

### Jittor · full-sft-minimal-candidate-v1-official

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/train/test_sft.py::test_full_sft_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" "$LOCAL_WRAPPER/run_official_with_pretrain_candidate_resolver.py" --backend jittor --device cuda --node 'tests/train/test_sft.py::test_full_sft_minimal' --output "$EVIDENCE/official.json"
```

原任务启动脚本：`run_candidate_full_sft_minimal.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

仓内复现入口（不同于未发布的包装器；不复现其 resolver/observer 行为）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_sft.py::test_full_sft_minimal' --output "$EVIDENCE/official.json"
```

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-full-sft-minimal-native-v1-junit"></a>

### 独立 PyTorch · full-sft-minimal-native-v1-junit

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 版本未记录; native PyTorch 版本未记录; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_sft.py::test_full_sft_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -m pytest -q -s -p pretrain_native_observer "$UPSTREAM/tests/train/test_sft.py::test_full_sft_minimal" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：`run_oracle_full_sft_minimal.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Native reference JUnit; setup/call/teardown phases not separately encoded by this JUnit. Not a Jittor acceptance claim.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-importance-candidate"></a>

### Jittor · importance-candidate

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 16 | 16 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_token_truncate_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_token_mask_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_sequence_truncate_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_sequence_mask_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_threshold_sensitivity`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_completion_mask`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_edge_cases`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_safety_bound`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_ess_uniform_weights`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_ess_varied_weights`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_clipped_frac_token_truncate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_clipped_frac_token_mask`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_clipped_frac_sequence_level`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestOffpolicyMetrics::test_kl_divergence_same_policy`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestOffpolicyMetrics::test_k3_kl_estimator`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestOffpolicyMetrics::test_chi2_divergence`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_vllm_importance_sampling_basic.py' --output "$EVIDENCE/importance/candidate.json"
```

原任务启动脚本：`run_candidate_importance.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-importance-oracle"></a>

### 独立 PyTorch · importance-oracle

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 16 | 16 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_token_truncate_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_token_mask_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_sequence_truncate_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_sequence_mask_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_threshold_sensitivity`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_completion_mask`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_edge_cases`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_safety_bound`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_ess_uniform_weights`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_ess_varied_weights`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_clipped_frac_token_truncate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_clipped_frac_token_mask`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_clipped_frac_sequence_level`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestOffpolicyMetrics::test_kl_divergence_same_policy`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestOffpolicyMetrics::test_k3_kl_estimator`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestOffpolicyMetrics::test_chi2_divergence`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/train/test_vllm_importance_sampling_basic.py' --output "$EVIDENCE/importance/oracle.json"
```

原任务启动脚本：`run_oracle_importance.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-lora-sft-minimal-candidate-v1-official"></a>

### Jittor · lora-sft-minimal-candidate-v1-official

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/train/test_sft.py::test_lora_sft_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" "$LOCAL_WRAPPER/run_official_with_pretrain_candidate_resolver.py" --backend jittor --device cuda --node 'tests/train/test_sft.py::test_lora_sft_minimal' --output "$EVIDENCE/official.json"
```

原任务启动脚本：`run_candidate_lora_sft_minimal.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

仓内复现入口（不同于未发布的包装器；不复现其 resolver/observer 行为）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_sft.py::test_lora_sft_minimal' --output "$EVIDENCE/official.json"
```

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-lora-sft-minimal-native-v1-junit"></a>

### 独立 PyTorch · lora-sft-minimal-native-v1-junit

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 版本未记录; native PyTorch 版本未记录; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_sft.py::test_lora_sft_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -m pytest -q -s -p pretrain_native_observer "$UPSTREAM/tests/train/test_sft.py::test_lora_sft_minimal" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：`run_oracle_lora_sft_minimal.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Native reference JUnit; setup/call/teardown phases not separately encoded by this JUnit. Not a Jittor acceptance claim.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-messages-host4-candidate-v1-official"></a>

### Jittor · messages-host4-candidate-v1-official

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_empty_rejected_messages_does_not_crash`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_valid_rejected_messages_preserved`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_parallel_tool_calls`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_is_auto_detected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_empty_rejected_messages_does_not_crash' --node 'tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_valid_rejected_messages_preserved' --node 'tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_parallel_tool_calls' --node 'tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_is_auto_detected' --output "$EVIDENCE/official.json"
```

原任务启动脚本：`run_candidate_messages_host4.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-messages-host4-native-v1-junit"></a>

### 独立 PyTorch · messages-host4-native-v1-junit

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU | 4 | 4 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 版本未记录; native PyTorch 版本未记录; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_empty_rejected_messages_does_not_crash`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_valid_rejected_messages_preserved`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_parallel_tool_calls`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_is_auto_detected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -m pytest -q -s "$UPSTREAM/tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_empty_rejected_messages_does_not_crash" "$UPSTREAM/tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_valid_rejected_messages_preserved" "$UPSTREAM/tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_parallel_tool_calls" "$UPSTREAM/tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_is_auto_detected" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：`run_oracle_messages_host4.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Native reference JUnit; setup/call/teardown phases not separately encoded by this JUnit. Not a Jittor acceptance claim.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-multi-teacher-candidate"></a>

### Jittor · multi-teacher-candidate

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_no_teacher`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_scalar_coef`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_zero_coef_no_injection`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef' --output "$EVIDENCE/multi-teacher/candidate.json"
```

原任务启动脚本：`run_candidate_multi_teacher.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-multi-teacher-candidate-l2"></a>

### Jittor · multi-teacher-candidate-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_no_teacher`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_scalar_coef`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_zero_coef_no_injection`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef' --output "$EVIDENCE/multi-teacher/candidate-l2.json"
```

原任务启动脚本：`run_candidate_multi_teacher_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-multi-teacher-oracle"></a>

### 独立 PyTorch · multi-teacher-oracle

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_no_teacher`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_scalar_coef`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_zero_coef_no_injection`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef' --output "$EVIDENCE/multi-teacher/oracle.json"
```

原任务启动脚本：`run_oracle_multi_teacher.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-multi-teacher-oracle-l2"></a>

### 独立 PyTorch · multi-teacher-oracle-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_no_teacher`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_scalar_coef`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_zero_coef_no_injection`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef' --output "$EVIDENCE/multi-teacher/oracle-l2.json"
```

原任务启动脚本：`run_oracle_multi_teacher_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-pretrain-minimal-candidate-v1-official"></a>

### Jittor · pretrain-minimal-candidate-v1-official

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 0 | 1 | 0 | 0 | 1 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

失败边界：兼容层缺少真实 SummaryWriter，实现前原始训练节点失败。

实际收集的完整官方 nodeid：

- [`tests/train/test_pt.py::test_pretrain_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

现存运行器无法独立还原当时实跑命令。

原任务启动脚本：未能还原。任务局部启动脚本未纳入本公开仓库。

命令来源：现存运行器不能独立还原历史原命令；此处仅列仓内复现入口.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

公开复现入口；原命令未能还原，等价性待核：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_pt.py::test_pretrain_minimal' --output "$EVIDENCE/official.json"
```

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-pretrain-minimal-candidate-v2-official"></a>

### Jittor · pretrain-minimal-candidate-v2-official

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/train/test_pt.py::test_pretrain_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

现存运行器无法独立还原当时实跑命令。

原任务启动脚本：未能还原。任务局部启动脚本未纳入本公开仓库。

命令来源：现存运行器不能独立还原历史原命令；此处仅列仓内复现入口.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

公开复现入口；原命令未能还原，等价性待核：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_pt.py::test_pretrain_minimal' --output "$EVIDENCE/official.json"
```

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-pretrain-minimal-candidate-v3-official"></a>

### Jittor · pretrain-minimal-candidate-v3-official

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/train/test_pt.py::test_pretrain_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" "$LOCAL_WRAPPER/run_official_with_pretrain_candidate_resolver.py" --backend jittor --device cuda --node 'tests/train/test_pt.py::test_pretrain_minimal' --output "$EVIDENCE/official.json"
```

原任务启动脚本：`run_candidate_pretrain_minimal.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

仓内复现入口（不同于未发布的包装器；不复现其 resolver/observer 行为）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_pt.py::test_pretrain_minimal' --output "$EVIDENCE/official.json"
```

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-pretrain-minimal-native-junit"></a>

### 独立 PyTorch · pretrain-minimal-native-junit

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA | 1 | 0 | 1 | 0 | 0 | 未核实 | 未检测 |

实测软件：Swift 版本未记录; native PyTorch 版本未记录; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

失败边界：原始原生节点在 ModelScope 模型解析时失败。

实际收集的完整官方 nodeid：

- [`tests/train/test_pt.py::test_pretrain_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

现存运行器无法独立还原当时实跑命令。

原任务启动脚本：未能还原。任务局部启动脚本未纳入本公开仓库。

命令来源：现存运行器不能独立还原历史原命令及进程退出码；JUnit/控制台原件仍仓外保留.

阶段边界：Native reference JUnit; setup/call/teardown phases not separately encoded by this JUnit. Not a Jittor acceptance claim.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-pretrain-minimal-native-v2-junit"></a>

### 独立 PyTorch · pretrain-minimal-native-v2-junit

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA | 1 | 0 | 1 | 0 | 0 | 未核实 | 未检测 |

实测软件：Swift 版本未记录; native PyTorch 版本未记录; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

失败边界：原始原生节点因 Value.__init__ 缺少 dtype 参数失败。

实际收集的完整官方 nodeid：

- [`tests/train/test_pt.py::test_pretrain_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

现存运行器无法独立还原当时实跑命令。

原任务启动脚本：未能还原。任务局部启动脚本未纳入本公开仓库。

命令来源：现存运行器不能独立还原历史原命令及进程退出码；JUnit/控制台原件仍仓外保留.

阶段边界：Native reference JUnit; setup/call/teardown phases not separately encoded by this JUnit. Not a Jittor acceptance claim.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-pretrain-minimal-native-v3-junit"></a>

### 独立 PyTorch · pretrain-minimal-native-v3-junit

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 版本未记录; native PyTorch 版本未记录; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_pt.py::test_pretrain_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -m pytest -q -s -p pretrain_native_observer "$UPSTREAM/tests/train/test_pt.py::test_pretrain_minimal" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：`run_oracle_pretrain_minimal.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Native reference JUnit; setup/call/teardown phases not separately encoded by this JUnit. Not a Jittor acceptance claim.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-provider-messages-host3-candidate-v1-official"></a>

### Jittor · provider-messages-host3-candidate-v1-official

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 3 | 3 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_multimodal_content_blocks`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_content_blocks`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_multimodal_content_blocks`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_multimodal_content_blocks' --node 'tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_content_blocks' --node 'tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_multimodal_content_blocks' --output "$EVIDENCE/official.json"
```

原任务启动脚本：`run_candidate_provider_messages_host3.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-provider-messages-host3-native-v1-junit"></a>

### 独立 PyTorch · provider-messages-host3-native-v1-junit

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU | 3 | 3 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 版本未记录; native PyTorch 版本未记录; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_multimodal_content_blocks`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_content_blocks`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_multimodal_content_blocks`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -m pytest -q -s "$UPSTREAM/tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_multimodal_content_blocks" "$UPSTREAM/tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_content_blocks" "$UPSTREAM/tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_multimodal_content_blocks" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：`run_oracle_provider_messages_host3.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Native reference JUnit; setup/call/teardown phases not separately encoded by this JUnit. Not a Jittor acceptance claim.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-candidate-build-cuda"></a>

### Jittor · ray-gkd-candidate-build-cuda

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_build_per_sample_teacher_output_uses_raw_input_length`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/megatron/test_ray_gkd.py::test_build_per_sample_teacher_output_uses_raw_input_length' --output "$EVIDENCE/ray-gkd/candidate-build-cuda.json"
```

原任务启动脚本：`run_candidate_ray_gkd_build_cuda.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-candidate-cpu4"></a>

### Jittor · ray-gkd-candidate-cpu4

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_collate_padding_free_offbyone_single_token`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_padding_free_drops_empty_placeholder`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_non_padding_free_stacks_on_batch_dim`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_opsd_keeps_teacher_length_not_student_target`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/megatron/test_ray_gkd.py::test_collate_padding_free_offbyone_single_token' --node 'tests/megatron/test_ray_gkd.py::test_collate_padding_free_drops_empty_placeholder' --node 'tests/megatron/test_ray_gkd.py::test_collate_non_padding_free_stacks_on_batch_dim' --node 'tests/megatron/test_ray_gkd.py::test_collate_opsd_keeps_teacher_length_not_student_target' --output "$EVIDENCE/ray-gkd/candidate-cpu4.json"
```

原任务启动脚本：`run_candidate_ray_gkd_cpu4.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-candidate-cuda4"></a>

### Jittor · ray-gkd-candidate-cuda4

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA | 0 | 0 | 0 | 0 | 0 | 1 | 未检测 |

实测软件：Swift 版本未记录; Jittor/compat None / None, torch API None; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

失败边界：运行器在收集官方节点前退出；此回执不证明官方测试通过。

未收集到官方节点；原收集失败保留。

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits' --output "$EVIDENCE/ray-gkd/candidate-cuda4.json"
```

原任务启动脚本：`run_candidate_ray_gkd_cuda4.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-candidate-cuda4-l2"></a>

### Jittor · ray-gkd-candidate-cuda4-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits' --output "$EVIDENCE/ray-gkd/candidate-cuda4-l2.json"
```

原任务启动脚本：`run_candidate_ray_gkd_cuda4_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-candidate-cuda4-v2"></a>

### Jittor · ray-gkd-candidate-cuda4-v2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits' --output "$EVIDENCE/ray-gkd/candidate-cuda4-v2.json"
```

原任务启动脚本：`run_candidate_ray_gkd_cuda4_v2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-candidate-scheduler-cpu3"></a>

### Jittor · ray-gkd-candidate-scheduler-cpu3

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 3 | 3 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_initializes_scheduler`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_none_when_not_configured`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_unknown_scheduler_raises`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_initializes_scheduler' --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_none_when_not_configured' --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_unknown_scheduler_raises' --output "$EVIDENCE/ray-gkd/candidate-scheduler-cpu3.json"
```

原任务启动脚本：`run_candidate_ray_gkd_scheduler_cpu3.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-candidate-topk-cpu4"></a>

### Jittor · ray-gkd-candidate-topk-cpu4

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_single_sample`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_two_samples`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_no_offset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_with_offsets`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_single_sample' --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_two_samples' --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_no_offset' --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_with_offsets' --output "$EVIDENCE/ray-gkd/candidate-topk-cpu4.json"
```

原任务启动脚本：`run_candidate_teacher_topk_cpu4.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-oracle-assemble-cpu"></a>

### 独立 PyTorch · ray-gkd-oracle-assemble-cpu

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_megatron_assemble_teacher_outputs_api_topk_rolls_labels`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cpu --node 'tests/megatron/test_ray_gkd.py::test_megatron_assemble_teacher_outputs_api_topk_rolls_labels' --output "$EVIDENCE/ray-gkd/oracle-assemble-cpu.json"
```

原任务启动脚本：`run_oracle_ray_gkd_assemble_cpu.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-oracle-build-cuda"></a>

### 独立 PyTorch · ray-gkd-oracle-build-cuda

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_build_per_sample_teacher_output_uses_raw_input_length`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/megatron/test_ray_gkd.py::test_build_per_sample_teacher_output_uses_raw_input_length' --output "$EVIDENCE/ray-gkd/oracle-build-cuda.json"
```

原任务启动脚本：`run_oracle_ray_gkd_build_cuda.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-oracle-cpu5"></a>

### 独立 PyTorch · ray-gkd-oracle-cpu5

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 5 | 4 | 1 | 0 | 0 | 1 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

失败边界：一个原始无 padding 拼接断言失败，其余四节点通过。

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_collate_padding_free_concat_and_offbyone_pad`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_padding_free_offbyone_single_token`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_padding_free_drops_empty_placeholder`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_non_padding_free_stacks_on_batch_dim`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_opsd_keeps_teacher_length_not_student_target`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cpu --node 'tests/megatron/test_ray_gkd.py::test_collate_padding_free_concat_and_offbyone_pad' --node 'tests/megatron/test_ray_gkd.py::test_collate_padding_free_offbyone_single_token' --node 'tests/megatron/test_ray_gkd.py::test_collate_padding_free_drops_empty_placeholder' --node 'tests/megatron/test_ray_gkd.py::test_collate_non_padding_free_stacks_on_batch_dim' --node 'tests/megatron/test_ray_gkd.py::test_collate_opsd_keeps_teacher_length_not_student_target' --output "$EVIDENCE/ray-gkd/oracle-cpu5.json"
```

原任务启动脚本：`run_oracle_ray_gkd_cpu5.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-oracle-cuda4"></a>

### 独立 PyTorch · ray-gkd-oracle-cuda4

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits' --output "$EVIDENCE/ray-gkd/oracle-cuda4.json"
```

原任务启动脚本：`run_oracle_ray_gkd_cuda4.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-oracle-cuda4-l2"></a>

### 独立 PyTorch · ray-gkd-oracle-cuda4-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits' --output "$EVIDENCE/ray-gkd/oracle-cuda4-l2.json"
```

原任务启动脚本：`run_oracle_ray_gkd_cuda4_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-oracle-scheduler-cpu4"></a>

### 独立 PyTorch · ray-gkd-oracle-scheduler-cpu4

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 4 | 3 | 1 | 0 | 0 | 1 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

失败边界：一个原始调度节点未能从记录的 Swift protocol 导入 Message。

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_initializes_scheduler`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_none_when_not_configured`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_unknown_scheduler_raises`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_generate_uses_multi_turn_scheduler`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cpu --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_initializes_scheduler' --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_none_when_not_configured' --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_unknown_scheduler_raises' --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_generate_uses_multi_turn_scheduler' --output "$EVIDENCE/ray-gkd/oracle-scheduler-cpu4.json"
```

原任务启动脚本：`run_oracle_ray_gkd_scheduler_cpu4.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-oracle-topk-cpu4"></a>

### 独立 PyTorch · ray-gkd-oracle-topk-cpu4

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 4 | 4 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_single_sample`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_two_samples`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_no_offset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_with_offsets`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cpu --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_single_sample' --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_two_samples' --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_no_offset' --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_with_offsets' --output "$EVIDENCE/ray-gkd/oracle-topk-cpu4.json"
```

原任务启动脚本：`run_oracle_teacher_topk_cpu4.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-rlhf-loss-candidate"></a>

### Jittor · rlhf-loss-candidate

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax' --output "$EVIDENCE/rlhf-loss/candidate.json"
```

原任务启动脚本：`run_candidate_rlhf_loss.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-rlhf-loss-candidate-l2"></a>

### Jittor · rlhf-loss-candidate-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax' --output "$EVIDENCE/rlhf-loss/candidate-l2.json"
```

原任务启动脚本：`run_candidate_rlhf_loss_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-rlhf-loss-oracle"></a>

### 独立 PyTorch · rlhf-loss-oracle

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax' --output "$EVIDENCE/rlhf-loss/oracle.json"
```

原任务启动脚本：`run_oracle_rlhf_loss.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-rlhf-loss-oracle-l2"></a>

### 独立 PyTorch · rlhf-loss-oracle-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax' --output "$EVIDENCE/rlhf-loss/oracle-l2.json"
```

原任务启动脚本：`run_oracle_rlhf_loss_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-rlhf-loss-oracle-placement"></a>

### 独立 PyTorch · rlhf-loss-oracle-placement

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype1]' --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype0]' --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype1]' --output "$EVIDENCE/rlhf-loss/oracle-placement.json"
```

原任务启动脚本：`run_oracle_rlhf_loss_placement.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-rlsd-candidate"></a>

### Jittor · rlsd-candidate

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 7 | 7 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/train/test_rlsd_reweight.py::test_matches_reference_full_rlsd`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_matches_reference_mixed_lambda`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_lambda_zero_is_plain_broadcast`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_clip_bounds_respected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_sign_flip_for_negative_advantage`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_negative_only_leaves_positive_sequences_untouched`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_no_grad_flows_through_reweight`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_rlsd_reweight.py' --output "$EVIDENCE/rlsd/candidate.json"
```

原任务启动脚本：`run_candidate_rlsd.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-rlsd-candidate-l2"></a>

### Jittor · rlsd-candidate-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 7 | 7 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/train/test_rlsd_reweight.py::test_matches_reference_full_rlsd`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_matches_reference_mixed_lambda`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_lambda_zero_is_plain_broadcast`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_clip_bounds_respected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_sign_flip_for_negative_advantage`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_negative_only_leaves_positive_sequences_untouched`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_no_grad_flows_through_reweight`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_rlsd_reweight.py' --output "$EVIDENCE/rlsd/candidate-l2.json"
```

原任务启动脚本：`run_candidate_rlsd_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-rlsd-oracle"></a>

### 独立 PyTorch · rlsd-oracle

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 7 | 7 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_rlsd_reweight.py::test_matches_reference_full_rlsd`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_matches_reference_mixed_lambda`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_lambda_zero_is_plain_broadcast`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_clip_bounds_respected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_sign_flip_for_negative_advantage`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_negative_only_leaves_positive_sequences_untouched`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_no_grad_flows_through_reweight`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/train/test_rlsd_reweight.py' --output "$EVIDENCE/rlsd/oracle.json"
```

原任务启动脚本：`run_oracle_rlsd.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-rlsd-oracle-l2"></a>

### 独立 PyTorch · rlsd-oracle-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 7 | 7 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_rlsd_reweight.py::test_matches_reference_full_rlsd`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_matches_reference_mixed_lambda`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_lambda_zero_is_plain_broadcast`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_clip_bounds_respected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_sign_flip_for_negative_advantage`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_negative_only_leaves_positive_sequences_untouched`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_no_grad_flows_through_reweight`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/train/test_rlsd_reweight.py' --output "$EVIDENCE/rlsd/oracle-l2.json"
```

原任务启动脚本：`run_oracle_rlsd_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-sdar-candidate"></a>

### Jittor · sdar-candidate

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 9 | 9 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_grad_only_through_student`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_sdar_loss.py' --output "$EVIDENCE/sdar/candidate.json"
```

原任务启动脚本：`run_candidate_sdar.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-sdar-candidate-l2"></a>

### Jittor · sdar-candidate-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 9 | 8 | 1 | 0 | 0 | 1 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

失败边界：原始 student 梯度断言失败：student_lp.grad 为 None；后续修正运行另行保留。

实际收集的完整官方 nodeid：

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_grad_only_through_student`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_sdar_loss.py' --output "$EVIDENCE/sdar/candidate-l2.json"
```

原任务启动脚本：`run_candidate_sdar_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-sdar-candidate-l2-v2"></a>

### Jittor · sdar-candidate-l2-v2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 9 | 9 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_grad_only_through_student`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_sdar_loss.py' --output "$EVIDENCE/sdar/candidate-l2-v2.json"
```

原任务启动脚本：`run_candidate_sdar_l2_v2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-sdar-oracle"></a>

### 独立 PyTorch · sdar-oracle

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 9 | 9 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_grad_only_through_student`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/train/test_sdar_loss.py' --output "$EVIDENCE/sdar/oracle.json"
```

原任务启动脚本：`run_oracle_sdar.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-sdar-oracle-l2"></a>

### 独立 PyTorch · sdar-oracle-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 9 | 9 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_grad_only_through_student`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/train/test_sdar_loss.py' --output "$EVIDENCE/sdar/oracle-l2.json"
```

原任务启动脚本：`run_oracle_sdar_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-sdar-oracle-l2-v2"></a>

### 独立 PyTorch · sdar-oracle-l2-v2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 9 | 9 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_grad_only_through_student`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/train/test_sdar_loss.py' --output "$EVIDENCE/sdar/oracle-l2-v2.json"
```

原任务启动脚本：`run_oracle_sdar_l2_v2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-teacher-advantage-candidate"></a>

### Jittor · teacher-advantage-candidate

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 2 | 2 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/utils/test_teacher_advantage.py::TestTeacherAdvantageMasking::test_teacher_helpers_ignore_nonfinite_padding`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_teacher_advantage.py)
- [`tests/utils/test_teacher_advantage.py::TestTeacherAdvantageMasking::test_teacher_kl_masks_padding_before_exp`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_teacher_advantage.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/utils/test_teacher_advantage.py' --output "$EVIDENCE/teacher-advantage/candidate.json"
```

原任务启动脚本：`run_candidate_teacher_advantage.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-teacher-advantage-oracle"></a>

### 独立 PyTorch · teacher-advantage-oracle

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 2 | 2 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/utils/test_teacher_advantage.py::TestTeacherAdvantageMasking::test_teacher_helpers_ignore_nonfinite_padding`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_teacher_advantage.py)
- [`tests/utils/test_teacher_advantage.py::TestTeacherAdvantageMasking::test_teacher_kl_masks_padding_before_exp`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_teacher_advantage.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/utils/test_teacher_advantage.py' --output "$EVIDENCE/teacher-advantage/oracle.json"
```

原任务启动脚本：`run_oracle_teacher_advantage.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-teacher-advantage-oracle-l2"></a>

### 独立 PyTorch · teacher-advantage-oracle-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 2 | 2 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/utils/test_teacher_advantage.py::TestTeacherAdvantageMasking::test_teacher_helpers_ignore_nonfinite_padding`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_teacher_advantage.py)
- [`tests/utils/test_teacher_advantage.py::TestTeacherAdvantageMasking::test_teacher_kl_masks_padding_before_exp`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_teacher_advantage.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/utils/test_teacher_advantage.py' --output "$EVIDENCE/teacher-advantage/oracle-l2.json"
```

原任务启动脚本：`run_oracle_teacher_advantage_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-transformers-engine-candidate"></a>

### Jittor · transformers-engine-candidate

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 0 | 0 | 0 | 0 | 1 | 2 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

失败边界：解析 Qwen 模型时收集失败，未执行原始节点。

未收集到官方节点；原收集失败保留。

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/candidate.json"
```

原任务启动脚本：`run_candidate_transformers_engine.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-transformers-engine-candidate-v2"></a>

### Jittor · transformers-engine-candidate-v2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 0 | 0 | 0 | 0 | 1 | 2 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

失败边界：解析 Qwen 模型时收集失败，未执行原始节点。

未收集到官方节点；原收集失败保留。

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/candidate-v2.json"
```

原任务启动脚本：`run_candidate_transformers_engine_v2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-transformers-engine-candidate-v3"></a>

### Jittor · transformers-engine-candidate-v3

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 0 | 0 | 0 | 0 | 1 | 2 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

失败边界：解析 Qwen 模型时收集失败，未执行原始节点。

未收集到官方节点；原收集失败保留。

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/candidate-v3.json"
```

原任务启动脚本：`run_candidate_transformers_engine_v3.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-transformers-engine-candidate-v5"></a>

### Jittor · transformers-engine-candidate-v5

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/infer/test_transformers_engine.py::test_batch_infer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)
- [`tests/infer/test_transformers_engine.py::test_stream_infer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)
- [`tests/infer/test_transformers_engine.py::test_single_infer_with_system`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" "$LOCAL_WRAPPER/run_official_with_qwen_child_observer.py" --backend jittor --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/candidate-v5.json"
```

原任务启动脚本：`run_candidate_transformers_engine_v5.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

仓内复现入口（不同于未发布的包装器；不复现其 resolver/observer 行为）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/candidate-v5.json"
```

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-transformers-engine-oracle"></a>

### 独立 PyTorch · transformers-engine-oracle

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/infer/test_transformers_engine.py::test_batch_infer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)
- [`tests/infer/test_transformers_engine.py::test_stream_infer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)
- [`tests/infer/test_transformers_engine.py::test_single_infer_with_system`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/oracle.json"
```

原任务启动脚本：`run_oracle_transformers_engine.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-transformers-engine-oracle-placement-v2"></a>

### 独立 PyTorch · transformers-engine-oracle-placement-v2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/infer/test_transformers_engine.py::test_batch_infer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)
- [`tests/infer/test_transformers_engine.py::test_stream_infer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)
- [`tests/infer/test_transformers_engine.py::test_single_infer_with_system`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/oracle-placement-v2.json"
```

原任务启动脚本：`run_oracle_transformers_engine_placement_v2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-gptq-native-original"></a>

### 独立 PyTorch · gptq-native-original

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA CUDA, one GPU | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/llm/test_template.py::TestTemplate::test_template`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/llm/test_template.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
$ORACLE_PY -m pytest -q -s -p gptq_template_native_resolver "$SWIFT/tests/llm/test_template.py::TestTemplate::test_template" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：`task-local GPU wrapper (unpublished)`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Independent native CUDA official original for the exact pinned Qwen2.5-3B GPTQ model; candidate L1 is separate and L2/L4 remain open.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-gptq-jittor-original"></a>

### Jittor · gptq-jittor-original

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA CUDA, one GPU | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

[Reviewed Jittor source repair](https://github.com/King-Wood-Shen/jittor/commit/700275e2933608dc3da6fbd6bbee648c4baf5a1d).

精确公开模型 Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4 修订 d7fdadddc1f49d915647a33696a10023602b528e；252 个量化层、74 个参数和 1117 个 buffer 实际驻留 CUDA。原例四条回复与独立原生原例一致，五次框架 fallback 检查均为零。AutoGPTQ 可选编译 CUDA 核不可用；逐元素 logits L2 与同步 L4 尚待验收。

实际收集的完整官方 nodeid：

- [`tests/llm/test_template.py::TestTemplate::test_template`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/llm/test_template.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
$CANDIDATE_PY -m pytest -q -s -p gptq_template_candidate_resolver "$SWIFT/tests/llm/test_template.py::TestTemplate::test_template" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：`task-local GPU wrapper (unpublished)`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：L1 for this one original: 252 quantized CUDA layers, all 74 parameters and 1117 buffers on cuda:0, four replies matched the independent native original, and five fallback checks stayed zero. Numerical logits L2 and synchronized L4 remain open.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-c-find-sub-module-no-build-failure"></a>

### Jittor · c-find-sub-module-no-build-failure

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 0 | 0 | 0 | 0 | 0 | 1 | 未检测 |

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

失败边界：首次 Jittor 运行在原节点收集前因精确核心未缓存而触发 BuildNotAllowed；后续 CPU 复测另行保留。

未收集到官方节点；原收集失败保留。

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node "tests/utils/test_torch_utils.py::TestTorchUtils::test_find_sub_module" --output "$EVIDENCE/find-sub-module-no-build/official.json"
```

原任务启动脚本：`run_missing_jittor_no_build.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Failed pre-collection attempt retained; zero selected nodes and zero coverage credit.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-c-find-sub-module-native-cpu"></a>

### 独立 PyTorch · c-find-sub-module-native-cpu

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/utils/test_torch_utils.py::TestTorchUtils::test_find_sub_module`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_torch_utils.py)

现存运行器无法独立还原当时实跑命令。

原任务启动脚本：未能还原。任务局部启动脚本未纳入本公开仓库。

命令来源：现存运行器不能独立还原历史原命令；此处仅列仓内复现入口.

阶段边界：Independent native original CPU assertion; matching pinned StructBERT checkpoint. Original CLI and launcher cannot be independently recovered from the retained receipt.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-c-find-sub-module-jittor-cpu"></a>

### Jittor · c-find-sub-module-jittor-cpu

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/utils/test_torch_utils.py::TestTorchUtils::test_find_sub_module`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_torch_utils.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node "tests/utils/test_torch_utils.py::TestTorchUtils::test_find_sub_module" --output "$EVIDENCE/find-sub-module-cpu/official.json"
```

原任务启动脚本：`run_official_cpu_compute_gpu_alloc_20261206.sbatch`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Original official CPU assertion only. Same pinned StructBERT model and checkpoint on both sides; Jittor model parameters observed on CPU. GPU allocation for the candidate is not CUDA computation. No independent numerical L2 or performance L4 claim.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-c-topk4-torch-cuda-20261208"></a>

### 独立 PyTorch · c-topk4-torch-cuda-20261208

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_single_sample`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_two_samples`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_no_offset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_with_offsets`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
PYTHONPATH="$PWD/tools" C_GPU_PLACEMENT_TRACE="$EVIDENCE/trace.jsonl" "$PY" tools/unit_topk4_cuda/run_gpu_fixture.py --backend torch --output "$EVIDENCE/official.json"
```

原任务启动脚本：`tools/unit_topk4_cuda/run_gpu_fixture.py`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：CUDA output-device configuration: unchanged original test file/assertions, helper device argument CPU -> CUDA. Helper assembles on CPU then transfers outputs to CUDA; not GPU-only assembly or a performance claim. L1/L2 passed; L3/L4 not applicable.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-c-topk4-jittor-cuda-20261208"></a>

### Jittor · c-topk4-jittor-cuda-20261208

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_single_sample`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_two_samples`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_no_offset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_with_offsets`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
PYTHONPATH="$PWD/tools" C_GPU_PLACEMENT_TRACE="$EVIDENCE/trace.jsonl" "$PY" tools/unit_topk4_cuda/run_gpu_fixture.py --backend jittor --output "$EVIDENCE/official.json"
```

原任务启动脚本：`tools/unit_topk4_cuda/run_gpu_fixture.py`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：CUDA output-device configuration: unchanged original test file/assertions, helper device argument CPU -> CUDA. Helper assembles on CPU then transfers outputs to CUDA; not GPU-only assembly or a performance claim. L1/L2 passed; L3/L4 not applicable.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-c-swift-forward4-shared-init-torch-cuda-20261208"></a>

### 独立 PyTorch · c-swift-forward4-shared-init-torch-cuda-20261208

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/tuners/test_swift_base.py::TestSwift::test_swift_lora_forward`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py)
- [`tests/tuners/test_swift_base.py::TestSwift::test_swift_prompt_forward`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py)
- [`tests/tuners/test_swift_base.py::TestSwift::test_swift_restuner_forward`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py)
- [`tests/tuners/test_swift_base.py::TestSwift::test_swift_side_bert`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
PYTHONPATH="$PWD/tools:$PYTHONPATH" C_GPU_SHARED_INITIALIZATION_MODE=capture C_GPU_SHARED_INITIALIZATION_DIR="$SHARED_INIT" C_GPU_PLACEMENT_TRACE="$EVIDENCE/$CASE-placement.jsonl" "$PY" tools/unit_swift_forward4_cuda_l2/run_gpu_fixture.py --backend torch --node "tests/tuners/test_swift_base.py::TestSwift::$CASE" --output "$EVIDENCE/$CASE-official.json"
```

原任务启动脚本：`tools/unit_swift_forward4_cuda_l2/run_gpu_fixture.py`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Explicit CUDA placement and shared native trainable initialization preserve original source/model/precision/algorithm/assertions. Four L1/L2 passes: 24 operand pairs, rtol1e-5/atol1e-8, maxabs7.152557373046875e-7, candidate fallback zero. No RNG-sequence identity, default-pin, L3 or L4 claim.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-c-swift-forward4-shared-init-jittor-cuda-20261208"></a>

### Jittor · c-swift-forward4-shared-init-jittor-cuda-20261208

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/tuners/test_swift_base.py::TestSwift::test_swift_lora_forward`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py)
- [`tests/tuners/test_swift_base.py::TestSwift::test_swift_prompt_forward`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py)
- [`tests/tuners/test_swift_base.py::TestSwift::test_swift_restuner_forward`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py)
- [`tests/tuners/test_swift_base.py::TestSwift::test_swift_side_bert`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
PYTHONPATH="$PWD/tools:$PYTHONPATH" C_GPU_SHARED_INITIALIZATION_MODE=replay C_GPU_SHARED_INITIALIZATION_DIR="$SHARED_INIT" C_GPU_PLACEMENT_TRACE="$EVIDENCE/$CASE-placement.jsonl" "$PY" tools/unit_swift_forward4_cuda_l2/run_gpu_fixture.py --backend jittor --node "tests/tuners/test_swift_base.py::TestSwift::$CASE" --output "$EVIDENCE/$CASE-official.json"
```

原任务启动脚本：`tools/unit_swift_forward4_cuda_l2/run_gpu_fixture.py`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

阶段边界：Explicit CUDA placement and shared native trainable initialization preserve original source/model/precision/algorithm/assertions. Four L1/L2 passes: 24 operand pairs, rtol1e-5/atol1e-8, maxabs7.152557373046875e-7, candidate fallback zero. No RNG-sequence identity, default-pin, L3 or L4 claim.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-a-math15b-original-torch-20261209"></a>

### 独立 PyTorch · a-math15b-original-torch-20261209

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_template/test_llm.py::test_qwen2_5_math`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -m pytest -q -s -p "$LOCAL_WRAPPER" "tests/test_align/test_template/test_llm.py::test_qwen2_5_math" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：未能还原。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Original 252416.0: one RTX4090; exact Math1.5B revision, BF16, Transformers4.56.2; original two-template equality and independent Native output parity pass (2x51 input, 2x128 generated tokens). L3/L4 source-inapplicable; no default-pin or internal-logit certification.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-a-math15b-original-jittor-20261209"></a>

### Jittor · a-math15b-original-jittor-20261209

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_template/test_llm.py::test_qwen2_5_math`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" -m pytest -q -s -p "$LOCAL_WRAPPER" "tests/test_align/test_template/test_llm.py::test_qwen2_5_math" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：未能还原。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Original 252421.0: one RTX4090; exact Math1.5B revision, BF16, Transformers4.56.2; original two-template equality and independent Native output parity pass (2x51 input, 2x128 generated tokens). L3/L4 source-inapplicable; no default-pin or internal-logit certification.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-a-sdar-two-returns-jittor-cuda-20261210"></a>

### Jittor · a-sdar-two-returns-jittor-cuda-20261210

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 2 | 2 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" -m pytest -q -s -p "$LOCAL_WRAPPER" "tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss" "tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate" --junitxml="$EVIDENCE/jittor-junit.xml"
```

原任务启动脚本：未能还原。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：253395.0: complete3loss/12metric L2 against completed independent Native253361.0 component; Native later launcher preflight failed and remains failed. Inputs exactly match retained oracle; float32 atol=rtol1e-5, maximum absolute error0, fallback0. Old original L1 reused; no new level-count duplication, backward, performance or default-pin certification. See support/evidence/a-sdar-two-return-metrics-20261210.json.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-a-qwen3-4b-original-torch-20261210"></a>

### 独立 PyTorch · a-qwen3-4b-original-torch-20261210

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_template/test_llm.py::test_qwen3`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -m pytest -q -s -p "$LOCAL_WRAPPER" "tests/test_align/test_template/test_llm.py::test_qwen3" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：未能还原。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Original 253416.0: oneRTX4090; exactQwen3-4B revision, BF16, Transformers4.56.2; fouractualcalls and originalSwift/Jinja equality pass. L1 only; allencodedinputs match Native, secondreply wordingdiffers after45generatedtokens. Numerical/taskquality L2 pending, not an automatic numericalfailure. L3/L4 sourceN/A; no defaultpin or visualsupport certification. See support/evidence/a-qwen3-4b-template-l1-20261210.json.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-a-qwen3-4b-original-jittor-20261210"></a>

### Jittor · a-qwen3-4b-original-jittor-20261210

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_template/test_llm.py::test_qwen3`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" -m pytest -q -s -p "$LOCAL_WRAPPER" "tests/test_align/test_template/test_llm.py::test_qwen3" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：未能还原。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Original 253434.0: oneRTX4090; exactQwen3-4B revision, BF16, Transformers4.56.2; fouractualcalls and originalSwift/Jinja equality pass. L1 only; allencodedinputs match Native, secondreply wordingdiffers after45generatedtokens. Numerical/taskquality L2 pending, not an automatic numericalfailure. L3/L4 sourceN/A; no defaultpin or visualsupport certification. See support/evidence/a-qwen3-4b-template-l1-20261210.json.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-a-sdar-three-returns-torch-cuda-20261210"></a>

### 独立 PyTorch · a-sdar-three-returns-torch-cuda-20261210

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -m pytest -q -s -p "$LOCAL_WRAPPER" "tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula" "tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta" "tests/train/test_sdar_loss.py::test_metrics_keys_present" --junitxml="$EVIDENCE/native-junit.xml"
```

原任务启动脚本：未能还原。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：253671.0 singleRTX4090; three original cases pass. Missing actual3loss/12metrics match under existing float32 atol=rtol1e-5, maxabs0, actual retained inputs matched, candidatefallback0. Existing node/level counts unchanged; no new L4 or fullnode/defaultpin certification. See support/evidence/a-sdar-three-return-metrics-20261210.json.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-a-sdar-three-returns-jittor-cuda-20261210"></a>

### Jittor · a-sdar-three-returns-jittor-cuda-20261210

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" -m pytest -q -s -p "$LOCAL_WRAPPER" "tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula" "tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta" "tests/train/test_sdar_loss.py::test_metrics_keys_present" --junitxml="$EVIDENCE/jittor-junit.xml"
```

原任务启动脚本：未能还原。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：253671.0 singleRTX4090; three original cases pass. Missing actual3loss/12metrics match under existing float32 atol=rtol1e-5, maxabs0, actual retained inputs matched, candidatefallback0. Existing node/level counts unchanged; no new L4 or fullnode/defaultpin certification. See support/evidence/a-sdar-three-return-metrics-20261210.json.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-a-sdar-beta-modes-returns-torch-cuda-20261210"></a>

### 独立 PyTorch · a-sdar-beta-modes-returns-torch-cuda-20261210

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -m pytest -q -s -p "$LOCAL_WRAPPER" "tests/train/test_sdar_loss.py::test_matches_reference_default_beta" "tests/train/test_sdar_loss.py::test_matches_reference_other_beta" "tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference" --junitxml="$EVIDENCE/native-junit.xml"
```

原任务启动脚本：未能还原。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：253799.0 singleRTX4090; three original cases pass. Missing actual5loss/20metrics match under existing float32 atol=rtol1e-5, maxabs0, actual retained inputs matched, candidatefallback0. Existing node/level counts unchanged; no new L4 or fullnode/defaultpin certification. See support/evidence/a-sdar-beta-modes-return-metrics-20261210.json.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-a-sdar-beta-modes-returns-jittor-cuda-20261210"></a>

### Jittor · a-sdar-beta-modes-returns-jittor-cuda-20261210

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" -m pytest -q -s -p "$LOCAL_WRAPPER" "tests/train/test_sdar_loss.py::test_matches_reference_default_beta" "tests/train/test_sdar_loss.py::test_matches_reference_other_beta" "tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference" --junitxml="$EVIDENCE/jittor-junit.xml"
```

原任务启动脚本：未能还原。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：253799.0 singleRTX4090; three original cases pass. Missing actual5loss/20metrics match under existing float32 atol=rtol1e-5, maxabs0, actual retained inputs matched, candidatefallback0. Existing node/level counts unchanged; no new L4 or fullnode/defaultpin certification. See support/evidence/a-sdar-beta-modes-return-metrics-20261210.json.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-b-cls-align-native-original-20261211"></a>

### 独立 PyTorch · b-cls-align-native-original-20261211

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_cls.py::test_llm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_cls.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -S "$LOCAL_WRAPPER"
```

原任务启动脚本：`$LOCAL_SLURM_SCRIPT`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Reused complete original 253452.0 on1RTX4090; no duplicate L1 count. Candidate is unpublished3305/C617. See support/evidence/b-cls-alignment-original-l1-20261211.json for separate scoped L3 composite; numericalL2, resume and default install are not granted.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-b-cls-align-jittor-original-20261211"></a>

### Jittor · b-cls-align-jittor-original-20261211

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_cls.py::test_llm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_cls.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" "$LOCAL_WRAPPER"
```

原任务启动脚本：`$LOCAL_SLURM_SCRIPT`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Reused complete original 254195.2 on1RTX4090; no duplicate L1 count. Candidate is unpublished3305/C617. See support/evidence/b-cls-alignment-original-l1-20261211.json for separate scoped L3 composite; numericalL2, resume and default install are not granted.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-c-pt-original-matched-l2-258905"></a>

### Jittor · c-pt-original-matched-l2-258905

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_pt.py::test_pretrain_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" -m pytest -q -s -p lora_sft_minimal_exact_assets_20261209 -p matched_training_trace "$UPSTREAM/tests/train/test_pt.py::test_pretrain_minimal" --junitxml="$EVIDENCE/PT-junit.xml"
```

原任务启动脚本：`release-route-gpu.sbatch`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Step 258905.3, one RTX 4090, cuda:0, dirty source 702c3349906152bc298a8ae4faec1bdc41bfffcc424593b710f52de896a4f208. Complete unchanged official call and two matched training/optimizer updates pass independent numerical L2 and raw-array L3 audit; L4 is source-inapplicable. Existing L1 and L3 counts are not duplicated; only L2 gains this node. Original JUnit does not separately encode setup/teardown phases. No default-installation, full-library or performance claim. Raw archive SHA256 25438974b0c8f7b2610d794eedd59ee214273d211471ae63a0d5d902ac41eac3; 248 manifest files verified. Historical independent Native references remain unchanged. Tested_GPU_bundle=702c3349906152bc298a8ae4faec1bdc41bfffcc424593b710f52de896a4f208; release_candidate_bundle=0be95b8f41cbafc5fed999cb5fc7e452f069267ccccf0d17c368e8c5be8793ae. The published core_commit binds release_candidate0be through the recorded existing-disabled0 AST equivalence; Job258905 executed702, not0be. The only additional change is a CPU test fixture with unchanged assertions.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-c-sft-original-matched-l2-258905"></a>

### Jittor · c-sft-original-matched-l2-258905

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_sft.py::test_lora_sft_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" -m pytest -q -s -p lora_sft_minimal_exact_assets_20261209 -p matched_training_trace -p sft_inference_capture "$UPSTREAM/tests/train/test_sft.py::test_lora_sft_minimal" --junitxml="$EVIDENCE/SFT-junit.xml"
```

原任务启动脚本：`release-route-gpu.sbatch`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Step 258905.4, one RTX 4090, cuda:0, dirty source 702c3349906152bc298a8ae4faec1bdc41bfffcc424593b710f52de896a4f208. Complete unchanged official call and two matched training/optimizer updates pass independent numerical L2 and raw-array L3 audit; all 12 actual prefill/decode calls pass. L4 is source-inapplicable. Existing L1 and L3 counts are not duplicated; only L2 gains this node. Original JUnit does not separately encode setup/teardown phases. No default-installation, full-library or performance claim. Raw archive SHA256 25438974b0c8f7b2610d794eedd59ee214273d211471ae63a0d5d902ac41eac3; 248 manifest files verified. Historical independent Native references remain unchanged. Tested_GPU_bundle=702c3349906152bc298a8ae4faec1bdc41bfffcc424593b710f52de896a4f208; release_candidate_bundle=0be95b8f41cbafc5fed999cb5fc7e452f069267ccccf0d17c368e8c5be8793ae. The published core_commit binds release_candidate0be through the recorded existing-disabled0 AST equivalence; Job258905 executed702, not0be. The only additional change is a CPU test fixture with unchanged assertions.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-f-omni-audio-native-260902"></a>

### 独立 PyTorch · f-omni-audio-native-260902

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 版本未记录; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_template/test_audio.py::test_qwen2_5_omni`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_audio.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" "$LOCAL_WRAPPER"
```

原任务启动脚本：`run_qwen2p5_omni_audio_native_exact_shared_deps_v2.sbatch`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Independent native original L1: numeric Slurm Step 260902.0, one RTX 4090. Original 128-token audio test passed 1/1 with unchanged response == response2. Native and Jittor executions are distinct. Peak allocated memory 22422848000 bytes. Isolated qwen-omni-utils 0.0.9 dependency; no Jittor acceptance credit from this native reference.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-f-omni-audio-jittor-261041"></a>

### Jittor · f-omni-audio-jittor-261041

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 版本未记录; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_template/test_audio.py::test_qwen2_5_omni`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_audio.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" "$LOCAL_WRAPPER"
```

原任务启动脚本：`run_qwen2p5_omni_audio_jittor_transpose_fix.sbatch`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Jittor original L2: numeric Slurm Step 261041.0, one RTX 4090. Original 128-token audio test passed 1/1 with unchanged response == response2. Native and Jittor executions are distinct. Peak allocated memory 22416923136 bytes. Task-private one-operation audio-pool transpose compatibility fix; earlier 260927.0 host-memory/shape failure retained privately. This certifies only the exact source, asset, input and runtime. L3 training and L4 performance are inapplicable to this original assertion; no default-installation or full-library claim.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-c-streaming4-native-nccl2-261025"></a>

### 独立 PyTorch · c-streaming4-native-nccl2-261025

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · 2 × NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_fetch_by_routing`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_injected_tags_route_correctly`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_interleave_preserves_per_dataset_tags`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_routing_matches_non_streaming`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
timeout --signal=TERM --kill-after=30s 300s srun --job-name=c-streaming4-native-nccl2 --nodes=1 --ntasks=2 --cpus-per-task=4 --gpus-per-task=1 --gpu-bind=single:1 --kill-on-bad-exit=1 --output="$EVIDENCE/native-rank-%t.log" "$ORACLE_PY" "$LOCAL_WRAPPER/run_streaming_rank.py"
```

原任务启动脚本：`streaming2rank.sbatch`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Step 261025.1; two ranks on two distinct physical RTX4090 GPUs, each visible as cuda:0. Four unique original nodes;4passed/40original barriers per rank (8,8,8,16), not8unique nodes. Native261025.1 is reused without rerun. Candidate262370.1 has zero fallback, exact per-rank NO_BUILD caches, CUDA int32[1] barrier markers with actual post-sync sum[1], original-source hashes and unchanged assertions. L1 functional NCCL/original assertions only; no additional numerical L2, training L3 or performance L4. Candidate CUDA12.2/NCCL2.18.3; Native Torch2.11.0+cu130/NCCL2.28.9. Bounded Socket path: NCCL_P2P_DISABLE=1, NCCL_IB_DISABLE=1, NCCL_SHM_DISABLE=1; no default SHM or full-library support claim. Candidate entry uses supported JT_MPI=0, Slurm allow-task-sharing, a private project cwd/root and unmodified find_spec(vllm)==None. No core source change; core bb35b7f56d9d3bbc18c0c55988281c4b8f7b1721. Archive05cfe54eae7fc27f6d786502c25e51b91df2144a7ea2ee1da09b8da2100559df;42files verified. Historical failures and CPU63 passes remain; move these4 existing accepted IDs from host to CUDA without increasing unique coverage.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-c-streaming4-candidate-nccl2-262370"></a>

### Jittor · c-streaming4-candidate-nccl2-262370

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · 2 × NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_fetch_by_routing`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_injected_tags_route_correctly`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_interleave_preserves_per_dataset_tags`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_routing_matches_non_streaming`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
timeout --signal=TERM --kill-after=30s 480s srun --job-name=c-streaming4-jittor-nccl2 --nodes=1 --ntasks=2 --cpus-per-task=4 --gpus-per-task=1 --gpu-bind=single:1 --gres-flags=allow-task-sharing --kill-on-bad-exit=1 --output="$EVIDENCE/candidate-rank-%t.log" "$CANDIDATE_PY" -I -S "$LOCAL_WRAPPER/raw_rank_preflight.py"
```

原任务启动脚本：`streaming2rank.sbatch`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Step 262370.1; two ranks on two distinct physical RTX4090 GPUs, each visible as cuda:0. Four unique original nodes;4passed/40original barriers per rank (8,8,8,16), not8unique nodes. Native261025.1 is reused without rerun. Candidate262370.1 has zero fallback, exact per-rank NO_BUILD caches, CUDA int32[1] barrier markers with actual post-sync sum[1], original-source hashes and unchanged assertions. L1 functional NCCL/original assertions only; no additional numerical L2, training L3 or performance L4. Candidate CUDA12.2/NCCL2.18.3; Native Torch2.11.0+cu130/NCCL2.28.9. Bounded Socket path: NCCL_P2P_DISABLE=1, NCCL_IB_DISABLE=1, NCCL_SHM_DISABLE=1; no default SHM or full-library support claim. Candidate entry uses supported JT_MPI=0, Slurm allow-task-sharing, a private project cwd/root and unmodified find_spec(vllm)==None. No core source change; core bb35b7f56d9d3bbc18c0c55988281c4b8f7b1721. Archive05cfe54eae7fc27f6d786502c25e51b91df2144a7ea2ee1da09b8da2100559df;42files verified. Historical failures and CPU63 passes remain; move these4 existing accepted IDs from host to CUDA without increasing unique coverage.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-e-ernie-jittor-original-262373"></a>

### Jittor · e-ernie-jittor-original-262373

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_template/test_llm.py::test_ernie`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
timeout --signal=TERM --kill-after=15s 25m "$CANDIDATE_PY" "$E_PRIVATE/ernie_jittor_candidate.py" --output "$EVIDENCE/official.json"
```

原任务启动脚本：`ernie_jittor_candidate.py`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Job/Step 262373/262373.0 on cscg-qh04, one physical RTX 4090 GPU-3c43713b-3ee9-956f-d6cd-95e55d2cdfea (physical1, cgroup-visible0), original one-case JUnit passed, Jittor CUDA fallback 0, sampled peak 1584 MiB, terminal Job and Step COMPLETED 0:0. Independent native original Step248023.0 passed on the same physical GPU; original Swift/Jinja response-equality assertion is the source-required functional comparison. No independent numerical L2 or speed claim. Detailed scope and preserved first failure: [中文证据](../support/evidence/e-ernie-official-cuda-20261214.md) / [English evidence](../support/evidence/e-ernie-official-cuda-20261214.en.md).

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-a-nemotron-supported-profile-original-262933"></a>

### Jittor · a-nemotron-supported-profile-original-262933

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat None / None, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/llm/test_custom.py::TestCustom::test_custom_model`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/llm/test_custom.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" -s -B -m pytest -q --rootdir="$SWIFT_SOURCE" -p no:cacheprovider -p nemo_supported_official_pytest_v4_20261214 "$SWIFT_SOURCE/tests/llm/test_custom.py::TestCustom::test_custom_model" --junitxml="$EVIDENCE/official/junit.xml"
```

原任务启动脚本：`run_nemo_supported_official_v4_20261214.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Step262933.0 on qh07,oneRTX4090,COMPLETED0:0. Original default/Jinja max_tokens512 assertion passes. Same-allocation L4 uses2warmups/5measurements perpath:latency ratios2.239344938/2.245033817<=3;peak ratios0.999135975<=2,all replies match Native.324FP16 CUDA parameters and6original build metadata files perCandidate process verified,fallback0. Existing last-position[1,256000]bounded-prefill L2 is reused,not recollected. Source1753 broadQA is not allgreen;no default installation/Core-main certification or whole-node publication claim.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-a-embedding-original-torch-20261216"></a>

### 独立 PyTorch · a-embedding-original-torch-20261216

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_embedding.py::test_embedding`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_embedding.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -s -B -m pytest -q -s --rootdir="$SOURCE" -p no:cacheprovider -p observe_embedding_native_original_20261215 "$SOURCE/tests/train/test_embedding.py::test_embedding" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：`run_embedding_native_original_20261215.sbatch`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Original267216.0: oneRTX4090; Native-only full437microsteps/110updates/22checkpoint readbacks,392optimizer counters exact at each save, actualBF16Flash forward/backward. Candidate original,L2/L4 pending; no default-runtime or whole-node credit.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-a-embedding-original-jittor-20261216"></a>

### Jittor · a-embedding-original-jittor-20261216

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / None, torch API None; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_embedding.py::test_embedding`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_embedding.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" -s -B -m pytest -q -s --rootdir="$SOURCE" -p no:cacheprovider -p observe_embedding_candidate_original_v3_20261216 "$SOURCE/tests/train/test_embedding.py::test_embedding" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：`run_embedding_candidate_original_v3_20261216.sbatch`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Original269015.0 on qh17/oneRTX4090 completes437microsteps,110updates,22fully-read checkpoints and all392optimizer counters at every original save;392FP32 adapter tensors change everycheckpoint,realBF16Flash forward/backward,fallback0. Native267216.0 reused. L1/L3only;L2/L4 remain open. Cold timing/allocator peaks are scheduling-only;existing one-thread DataLoader warning retained. Public source9896a644;no production patch or whole-node/default-installation credit.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-a-modernbert-original-jittor-20261216"></a>

### Jittor · a-modernbert-original-jittor-20261216

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / None, torch API None; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_cls.py::test_bert`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_cls.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" -s -B -m pytest -q -s --rootdir="$SOURCE" -p no:cacheprovider -p observe_modernbert_candidate_original_v7_20261216 "$SOURCE/tests/train/test_cls.py::test_bert" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：`run_modernbert_candidate_original_v7_20261216.sbatch`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：269473.0, one RTX 4090. Original SDPA training and inference complete, 990 microsteps, 248 Trainer updates, five checkpoint readbacks and 20 CUDA inference samples, framework fallback zero. Native263929.0 reused. L1/L3 only.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra3-pt-mllm-native-20261223"></a>

### 独立 PyTorch · astra3-pt-mllm-native-20261223

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_pt.py::test_mllm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -uB "$LOCAL_WRAPPER/run.py"
```

原任务启动脚本：`astra3-pt40full513 single-GPU wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Full exact original pytest node; original source and assertions unchanged.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra3-qwen-vl-native-20261223"></a>

### 独立 PyTorch · astra3-qwen-vl-native-20261223

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_template/test_vision.py::test_qwen_vl`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -uB "$LOCAL_WRAPPER/run.py"
```

原任务启动脚本：`astra3-qvfontn single-GPU wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：Full exact original pytest node; original source and assertions unchanged.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra3-streaming16-reused-train-20261223"></a>

### 独立 PyTorch · astra3-streaming16-reused-train-20261223

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_sft.py::test_mllm_streaming`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -uB "$LOCAL_WRAPPER/run.py"
```

原任务启动脚本：`astra3-stream16verify single-GPU wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：分阶段验收：同一官方节点的16步训练和合并由先前单卡阶段完成并核验；本次pytest钩子只复用该checkpoint-16，随后在未修改的官方测试体内执行完整 infer_main 并通过。不是同一进程内从训练到推理的无缝全程运行。

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra3-dataset-vllm-origin-native-20261226"></a>

### 独立 PyTorch · astra3-dataset-vllm-origin-native-20261226

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/deploy/test_dataset.py::test_vllm_origin`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_dataset.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$PN" -P -B "$LOCAL_WRAPPER/run_vllm_origin.py" --out "$WORK/native"
```

原任务启动脚本：`astra3 dataset vllm_origin single-GPU wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：306504.0，qh04，单张 RTX 4090。原生 PyTorch 功能对照，1000 个请求均返回非空 choices。私有副本的 InferRequest 接收 dataset 路由字段但不传给服务端（分支提交 46b0851）。官方测试、输入、断言和阈值未变。未计入 Jittor 或数值验收。

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra3-dataset-vllm-native-20261226"></a>

### 独立 PyTorch · astra3-dataset-vllm-native-20261226

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/deploy/test_dataset.py::test_vllm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_dataset.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$PN" -P -B "$LOCAL_WRAPPER/run_vllm.py" --out "$WORK/native"
```

原任务启动脚本：`astra3 dataset vllm single-GPU wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：306505.0，qh06，单张 RTX 4090。原生 PyTorch 功能对照，1000 个请求均返回非空 choices。私有副本的 InferRequest 接收 dataset 路由字段但不传给服务端（分支提交 46b0851）。官方测试、输入、断言和阈值未变。未计入 Jittor 或数值验收。

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra3-freeze-lora-aligner-native-20261224"></a>

### 独立 PyTorch · astra3-freeze-lora-aligner-native-20261224

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_freeze.py::test_lora_aligner`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_freeze.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -B -u "$M/run.py"
```

原任务启动脚本：`astra3 freeze-align-native single-GPU wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：299815.0 在 qh04 单张 RTX 4090 完成原生训练。原例请求设备 0,1，设备保护将可见范围保持为分配的 0。Qwen2-VL-7B-Instruct (ddf2be4)，Transformers 5.13.0，冻结语言和视觉主干，仅对齐层启用 LoRA。38 条训练、2 条验证，完成 5 步，显存采样峰值 23,788 MiB。仅原生对照，未计入 Jittor 验收。 SHA-256 (adapter) 3487f9b039344c84f6e86e8bef2946ab0e2252c98469e09e8d6159d4612c6283.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra3-qwen25vl-image-native-20261226"></a>

### 独立 PyTorch · astra3-qwen25vl-image-native-20261226

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.5.1+cu124; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$D/env/bin/python" -B -u "$R/runner/run.py"
```

原任务启动脚本：`astra3 Qwen2.5-VL native single-GPU wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：306934.0，cscg-qh04，单张 RTX 4090。Qwen2.5-VL-3B-Instruct、vLLM 0.7.3、Transformers 4.49.0，64 个生成 token 的完整文本通过原断言。保留 306511.0 原生失败记录，两个环境的展开前输入相同，生成从第 3 个 token 开始不同。仅原生功能对照，不计入 Jittor 或数值验收。 SHA-256 (JUnit) 8528c793b104862cb50fc582a7817669c18f5e628e330e53d038c4a20965757c.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra3-qwen25vl-video-native-20261226"></a>

### 独立 PyTorch · astra3-qwen25vl-video-native-20261226

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.5.1+cu124; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl_video`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$D/env/bin/python" -B -u "$R/runner/run.py"
```

原任务启动脚本：`astra3 Qwen2.5-VL native single-GPU wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：307014.0，cscg-qh04，单张 RTX 4090。Qwen2.5-VL-3B-Instruct、vLLM 0.7.3、Transformers 4.49.0，64 个生成 token 的完整文本通过原断言。原视频按 URL 映射至离线副本，解码 18 帧。预热时的最大多模态长度警告针对模拟输入，实测输入 2716 个 token。退出时出现 NCCL 清理警告。仅原生功能对照，不计入 Jittor 或数值验收。 SHA-256 (JUnit) 1b2cc6fa9e7de7637596557cc5d52b3960fe966d2696d060d387be2276028db4.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra3-lmdeploy-dataset-native-20261227"></a>

### 独立 PyTorch · astra3-lmdeploy-dataset-native-20261227

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.5.1+cu124; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/deploy/test_dataset.py::test_lmdeploy`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_dataset.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$PN" -P -B "$D/run_lm.py" --out "$WORK/native"
```

原任务启动脚本：`astra3 LMDeploy dataset single-GPU wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：311470.0，qh04，单张 RTX 4090。原生 PyTorch 功能对照使用 LMDeploy 0.7.1、Transformers 4.48.3 和 Qwen2-7B-Instruct 39693e977abe。311137.0、311309.0 在默认 KV 比例 0.8 下超时。仅该私有副本将比例调至 0.5，保留完整调优和 810 秒外层限时。沿用 dataset 路由字段兼容处理。配置补丁 9c5367d。原测试未改，1000 次聊天请求均返回 HTTP 200 和非空 choices。清理时报告一个残留信号量。仅此配置通过，不计入 Jittor、数值或性能验收。 JUnit SHA-256 0a54305e67f3fa21f4b4c9285487ff8a714780c71fd72e4b67df39860e3751c5.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-qwen-vl-lmdeploy-native-20261228"></a>

### 独立 PyTorch · astra2-qwen-vl-lmdeploy-native-20261228

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.5.1+cu124; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_lmdeploy_vlm.py::test_qwen_vl`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_lmdeploy_vlm.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -Bu "$exec_script"
```

原任务启动脚本：`astra2 LMDeploy single-GPU native wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：311553.0 · qh10 · 1 × RTX 4090 · Qwen/Qwen-VL-Chat bd2c1edd · LMDeploy 0.7.1 · FFN 11008 (791060f). 原生端使用 Transformers 4.48.3 和独立修复 8eee23e，按模型分词器格式补全图片编号。两路输入均为 285 个标记，均生成 17 个标记。 两端配置不同。Swift 路径输入一致，但视觉特征不同，生成的第 13 个标记首次分歧。原回复相等断言在本端通过，跨端 L2 未通过，未授予性能或完整验收。 JUnit SHA-256 4d4265bf68a8074282e8d1a28d1ddd812a6a857db3ecdd91640d789e45081dba.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-qwen-vl-lmdeploy-candidate-20261228"></a>

### Jittor · astra2-qwen-vl-lmdeploy-candidate-20261228

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_lmdeploy_vlm.py::test_qwen_vl`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_lmdeploy_vlm.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -Bu "$exec_script"
```

原任务启动脚本：`astra2 LMDeploy single-GPU candidate wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：311520.0 · qh10 · 1 × RTX 4090 · Qwen/Qwen-VL-Chat bd2c1edd · LMDeploy 0.7.1 · FFN 11008 (791060f). 候选端使用 Transformers 4.56.2 和独立修复 fe8c16b，构造空模型时禁用随机初始化。管线和 Swift 的输入分别为 280 和 285 个标记，均生成 14 个标记。 两端配置不同。Swift 路径输入一致，但视觉特征不同，生成的第 13 个标记首次分歧。原回复相等断言在本端通过，跨端 L2 未通过，未授予性能或完整验收。 JUnit SHA-256 8fc14d1ce5c62fab6f3e1082728b41002c5deed2328fbf208e6cda2031f04cff.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-yi-vl-native-312050"></a>

### 独立 PyTorch · astra2-yi-vl-native-312050

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.5.1+cu124; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_template/test_vision.py::test_yi_vl`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -Bu "$BASE/run.py"
```

原任务启动脚本：`astra2 Yi-VL single-GPU native wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：312050.0 · qh04 · 1 × RTX 4090 · Yi-VL-6B ad4c640 · Transformers 4.48.3 · Swift dc3048a · Yi f73194c. 原始 pytest 节点通过，包含两轮问答，无回复断言。独立配置的两端 820 项状态、输入、11 和 128 个生成词元及回复一致。两轮分别有 538,544 和 5,837,118 个分数不相等，最大绝对差为 0.21875 和 0.25。L2 未通过，不计入完整验收。 JUnit SHA-256 342d47b4b164e7576e836b25ef3c492b23d0a9f7cb190ccf6557589be27328e1.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-yi-vl-candidate-312319"></a>

### Jittor · astra2-yi-vl-candidate-312319

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_template/test_vision.py::test_yi_vl`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -Bu "$BASE/run3.py"
```

原任务启动脚本：`astra2 Yi-VL single-GPU candidate wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：312319.0 · qh15 · 1 × RTX 4090 · Yi-VL-6B ad4c640 · Transformers 4.48.3 · Swift dc3048a · Yi f73194c. 原始 pytest 节点通过，包含两轮问答，无回复断言。独立配置的两端 820 项状态、输入、11 和 128 个生成词元及回复一致。两轮分别有 538,544 和 5,837,118 个分数不相等，最大绝对差为 0.21875 和 0.25。L2 未通过，不计入完整验收。 候选使用 FP32 旋转频率计算和预编译的 BF16 FlashAttention 扩展（e2a989a），零回退。312051.0 与 312174.0 超时。 JUnit SHA-256 59cb9407144afabd0ea8146a34f47740e5c6cb49242813490ed2c4e79583d4d4.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-codegeex4-native-312408"></a>

### 独立 PyTorch · astra2-codegeex4-native-312408

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.6.0+cu124; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_template/test_llm.py::test_codegeex4`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -Bu "$BASE/run.py"
```

原任务启动脚本：`astra2 CodeGeeX4 single-GPU native wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：312408.0 · qh04 · 1 × RTX 4090 · ZhipuAI/codegeex4-all-9b · Transformers 4.56.2. 原例四轮通过，未断言回复相等。两端使用旧式生成缓存接口。284 项状态仅旋转频率缓冲区类型不同，原生为 BF16，候选为 FP32。第二轮前 8 步输入相同，853,940 个分数不同，最大绝对差 0.1875。第 8 步原生选择 99343，候选选择 102394。L2 未通过，不计入完整验收。 JUnit SHA-256 121fda4668e8dcf65471fcfc1e9d4bf46587a093d089ef6d9cc0f5755d257858.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-codegeex4-candidate-312409"></a>

### Jittor · astra2-codegeex4-candidate-312409

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_template/test_llm.py::test_codegeex4`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -Bu "$BASE/run.py"
```

原任务启动脚本：`astra2 CodeGeeX4 single-GPU candidate wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：312409.0 · qh04 · 1 × RTX 4090 · ZhipuAI/codegeex4-all-9b · Transformers 4.56.2. 原例四轮通过，未断言回复相等。两端使用旧式生成缓存接口。284 项状态仅旋转频率缓冲区类型不同，原生为 BF16，候选为 FP32。第二轮前 8 步输入相同，853,940 个分数不同，最大绝对差 0.1875。第 8 步原生选择 99343，候选选择 102394。L2 未通过，不计入完整验收。 候选使用预编译的 BF16 FlashAttention 扩展，回退为零。 JUnit SHA-256 1b51c7da07093641781a958a80cb1af9595a022638dd87dc8fcd8926bee37316.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-valley-native-312834"></a>

### 独立 PyTorch · astra2-valley-native-312834

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.5.1+cu124; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_template/test_vision.py::test_valley`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -Bu "$BASE/run.py"
```

原任务启动脚本：`astra2 Valley single-GPU native wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：312834.0 · qh08 · 1 × RTX 4090 · Valley-Eagle-7B 4817fd0 · Transformers 4.55.2 · Swift ff512877 · Valley 17e564d. 原始 pytest 节点通过，包含两轮问答，无回复断言。独立配置的两端 1187 项状态、输入、8 和 7 个生成词元及回复一致。两轮分别有 1,040,978 和 957,279 个分数不相等，最大绝对差为 0.1875 和 0.25。L2 未通过，不计入完整验收。 JUnit SHA-256 6c25ca5fb78a647de04ced44050c68c6a08028e1776fde9f5325d75b2d90dea3.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-valley-candidate-312909"></a>

### Jittor · astra2-valley-candidate-312909

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_template/test_vision.py::test_valley`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -Bu "$BASE/run2.py"
```

原任务启动脚本：`astra2 Valley single-GPU candidate wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：312909.0 · qh15 · 1 × RTX 4090 · Valley-Eagle-7B 4817fd0 · Transformers 4.55.2 · Swift ff512877 · Valley 17e564d. 原始 pytest 节点通过，包含两轮问答，无回复断言。独立配置的两端 1187 项状态、输入、8 和 7 个生成词元及回复一致。两轮分别有 1,040,978 和 957,279 个分数不相等，最大绝对差为 0.1875 和 0.25。L2 未通过，不计入完整验收。 候选使用 FP32 旋转频率计算和 BF16 视觉注意力层，零回退。首次候选作业 312835 超时。 JUnit SHA-256 0376930cb3206a4565a952baae2a629bbda13ae95963e799b622eb474a13e8ee.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-moe-native-312933"></a>

### 独立 PyTorch · astra2-moe-native-312933

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_sft.py::test_moe`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -Bu "$BASE/run.py"
```

原任务启动脚本：`astra2 MoE single-GPU native wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：312933.0 · qh06 · 1 × RTX 4090 · Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4 · Transformers 4.55.2. 原生 pytest 通过。中英文 Alpaca 各取 100 条，训练 25 步，保存适配器后推理 2 条。99 个训练微批次和 5 个评估批次的损失均有限。第 1 步梯度范数为 NaN，第 5、10、15、20、25 步记录均有限。仅登记原生执行，不授予跨框架验收。 JUnit SHA-256 44dacfac3cb52e55d1e51b844d4a6cc29f0e060a414bc607441ee70a23952267.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-gpt-oss-native-313435"></a>

### 独立 PyTorch · astra2-gpt-oss-native-313435

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_template/test_llm.py::test_gpt_oss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -Bu "$BASE/run.py"
```

原任务启动脚本：`astra2 GPT-OSS single-GPU native wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：313435.0 · qh04 · 1 × RTX 4090 · GPT-OSS-20B MXFP4 · Transformers 4.56.2. 原生 pytest 通过。输入 73 个词元，保留 128 步、每步 201088 个分数。仅登记原生执行，跨框架数值尚未验收。 JUnit SHA-256 2da3caeab57e2a903da1aa76e79d3e38622884c1545d9dd21c5072d33ef6baa6.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-streaming-native-ce128-313664"></a>

### 独立 PyTorch · astra2-streaming-native-ce128-313664

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_sft.py::test_llm_streaming`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -Bu "$BASE/run.py"
```

原任务启动脚本：`astra2 streaming CE128 single-GPU native wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：313664.0 · qh04 · 1 × RTX 4090 · Qwen2-7B-Instruct · Transformers 4.56.2. 原生修复配置通过。保留原例参数与 96 片 Chinese-C4 数据，按 128 个词元分块计算 FP32 交叉熵及反向梯度，按全批次归约。16 步、64 个微批次的损失均有限。保存并合并 LoRA 后通过标准输入发送“你好”，收到非空回复。仅登记此配置的原生执行。未授予固定配置或跨框架验收。 JUnit SHA-256 92f49aa4dc9a72a90e31582825a863e9638ec833f72820c996d22cf354b76a11.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-vl-rows-native-313761"></a>

### 独立 PyTorch · astra2-vl-rows-native-313761

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/deploy/test_logprobs.py::test_vllm_vlm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_logprobs.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
$P -BSu frame_worker.py
```

原任务启动脚本：`astra2 Qwen2-VL single-GPU native deployment`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：313761.0 · qh04 · 1 × RTX 4090 · Qwen2-VL-7B-Instruct · vLLM 0.29.0. 原生修复配置通过。独立视觉后端按时间分批，逐位置的 MLP 和旋转编码每块最多 8192 行，保留整帧注意力、全部输入、32768 上限和 0.9 显存比例。可用 KV 容量为 42288 个词元。两个样本共输入 1504 个词元、生成 55 个。仅登记原生执行，不计固定版或跨框架验收。 JUnit SHA-256 65247bcd78ffc88df8a2f44c62a8f6db996aec38697e1637a5f78c7f71d92a61.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra3-full-aligner-native-20261228"></a>

### 独立 PyTorch · astra3-full-aligner-native-20261228

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_freeze.py::test_full_aligner`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_freeze.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -B -u "$M/run.py"
```

原任务启动脚本：`astra3 full aligner native single-GPU wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：314071.0 在 cscg-qh04 单张 RTX 4090 上训练 Qwen2-VL-7B-Instruct。原例请求 0,1，设备保护将可见范围保持在分配的 0。原生对照完成 5 步，视觉和语言主干冻结，仅对齐层 44,575,744 个参数可训练。未覆盖双卡拓扑、Jittor 或数值验收。 SHA-256 (JUnit) 8ef3e9ee61a8eeaf3d1352974d2cd045e91687350670def71a5e3a187ffbc3bf.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-offload-native-314248"></a>

### 独立 PyTorch · astra2-offload-native-314248

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_vllm_vlm.py::test_qwen2_5_omni`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
$P -BSu worker.py
```

原任务启动脚本：`astra2 single-node multimodal single-GPU native deployment`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：314248.0 · cscg-qh04 · 1 × RTX 4090 · Qwen/Qwen2.5-Omni-7B · vLLM 0.29.0 · bfloat16 · cpu_offload_gb=9.0 · gpu_memory_utilization=0.6 · max_model_len=8192. 原生端采用 vLLM 内置权重暂存，保留官方输入和断言，单卡执行通过。仅登记修复配置的原生执行，固定版及跨框架数值验收未计入。 JUnit SHA-256 74e2681cd2e24f0a1ad41157c9e5fca6aeae5bd135238c48f5b5f971f94b06d5.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-offload-native-314545"></a>

### 独立 PyTorch · astra2-offload-native-314545

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_vllm_vlm.py::test_minicpmv_2_5`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
$P -BSu worker.py
```

原任务启动脚本：`astra2 single-node multimodal single-GPU native deployment`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：314545.0 · cscg-qh06 · 1 × RTX 4090 · OpenBMB/MiniCPM-Llama3-V-2_5 · vLLM 0.29.0 · float16 · cpu_offload_gb=7.0 · gpu_memory_utilization=0.6 · max_model_len=4096. 原生端通过原始 tokenizer.json 恢复 BPE 合并与换行，提示词 19 个词元，使用 vLLM 内置语言层权重暂存，保留官方输入和断言，单卡执行通过。仅登记修复配置的原生执行，固定版及跨框架数值验收未计入。 JUnit SHA-256 6169869767d50bd22035d41cb90347219364951a6962f21ffc70936fbd675713.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-offload-native-314868"></a>

### 独立 PyTorch · astra2-offload-native-314868

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_vllm_vlm.py::test_glm4_1v`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
$P -BSu worker.py
```

原任务启动脚本：`astra2 single-node multimodal single-GPU native deployment`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：314868.0 · cscg-qh04 · 1 × RTX 4090 · ZhipuAI/GLM-4.1V-9B-Thinking · vLLM 0.29.0 · bfloat16 · cpu_offload_gb=11.0 · gpu_memory_utilization=0.6 · max_model_len=4096. 原生端使用 vLLM 内置 MLP 权重暂存，按官方原例执行，输入 741 个词元，输出 64 个词元，达到长度上限。该节点仅打印回答，没有文本断言。单独核对了非空输出。仅登记修复配置的原生执行。 JUnit SHA-256 22a4618d24d347092cf97345dffb7b737d5fc6e6fbdefb687603e6904f5672c8.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra3-glm41-template-native-314982"></a>

### 独立 PyTorch · astra3-glm41-template-native-314982

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_template/test_vision.py::test_glm4_1v`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -Bu "$DIR/runner.py"
```

原任务启动脚本：`astra3 GLM-4.1V native single-GPU template wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：314982.0 在 cscg-qh04 单张 RTX 4090 上用 Transformers 5.13.0 加载 GLM-4.1V-9B-Thinking。设备保护将原例请求的 0,1,2,3 限制到已分配的 0，10,292,777,472 个 BF16 参数均在 cuda:0。Swift 与 Jinja 使用相同的两张图片，128 token 上限下返回的非空文本逐字相同。原断言只比较模板输出，未验证回答完整性、语义正确性、多卡或 Jittor。 SHA-256 (JUnit) cf521140f12818f6cf3bda4e075ccb48699d8bde37bc709846a15f26af29be29. SHA-256 (UTF-8) da783cbbfd12b306e81de2d9ce058b1f96d7d61f44d0169a6aecc5fef454cefc.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-offload-native-315125"></a>

### 独立 PyTorch · astra2-offload-native-315125

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_vllm_vlm.py::test_glm4v`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
$P -BSu worker.py
```

原任务启动脚本：`astra2 single-node multimodal single-GPU native deployment`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：315125.0 · cscg-qh04 · 1 × RTX 4090 · ZhipuAI/glm-4v-9b · vLLM 0.29.0 · bfloat16 · cpu_offload_gb=16.0 · gpu_memory_utilization=0.6 · max_model_len=4096. 原生端使用 vLLM 内置语言层 MLP 和注意力投影权重暂存，按官方原例执行，输入 1612 个词元，输出 64 个词元，达到长度上限。该节点仅打印回答，没有文本断言。单独核对了非空输出。仅登记修复配置的原生执行。 JUnit SHA-256 4b4b6e8dcb2637580a2ecb5f791e79b9efc0e9a015ef18927c2df1754c321669.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-offload-native-315247"></a>

### 独立 PyTorch · astra2-offload-native-315247

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_vllm_vlm.py::test_kimi_vl`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
$P -BSu worker.py
```

原任务启动脚本：`astra2 single-node multimodal single-GPU native deployment`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：315247.0 · cscg-qh10 · 1 × RTX 4090 · moonshotai/Kimi-VL-A3B-Instruct · vLLM 0.29.0 · bfloat16 · cpu_offload_gb=23.0 · gpu_memory_utilization=0.6 · max_model_len=4096. 原生端使用 vLLM 内置路由专家权重暂存（实际 23.38 GiB），按官方原例执行，输入 808 个词元，输出 64 个词元，达到长度上限。该节点仅打印回答，没有文本断言。单独核对了非空输出。仅登记修复配置的原生执行。 JUnit SHA-256 8993a6bedb1593f7c46622975c6bd01cde8dd4ae5b80f32920e270d245b14856.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-offload-native-315541"></a>

### 独立 PyTorch · astra2-offload-native-315541

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_vllm_vlm.py::test_qwen2_audio`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
SAMPLING_RATE=16000 SWIFT_AUDIO_LOAD_BACKEND=librosa $P -BSu worker.py
```

原任务启动脚本：`astra2 single-node multimodal single-GPU native deployment`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：315541.0 · cscg-qh04 · 1 × RTX 4090 · Qwen/Qwen2-Audio-7B-Instruct · vLLM 0.29.0 · bfloat16 · cpu_offload_gb=9.0 · gpu_memory_utilization=0.6 · max_model_len=8192. Swift 以 librosa 将原始 weather.wav 重采样至 16 kHz，默认重采样路径此前未通过文本断言。原生端采用 vLLM 内置权重暂存，保留官方输入和断言，单卡执行通过。仅登记修复配置的原生执行，固定版及跨框架数值验收未计入。 JUnit SHA-256 60b46cf0fdc8a67ddaac908dfce68b4b29c972d040a8b933d2893bbda0d7f849.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra3-logprobs-vllm-native-20261229"></a>

### 独立 PyTorch · astra3-logprobs-vllm-native-20261229

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/deploy/test_logprobs.py::test_vllm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_logprobs.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$PN" -P -B "$LOCAL_WRAPPER/run_vllm.py" --out "$WORK/native"
```

原任务启动脚本：`astra1 logprobs vllm single-GPU wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：274132.0 在 qh04 单张 RTX 4090 上通过原生部署功能测试。普通与流式请求均返回 HTTP 200。两次均答 28622，正确答案为 28782。未判定数值或性能通过。

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra3-logprobs-vllm-origin-native-20261229"></a>

### 独立 PyTorch · astra3-logprobs-vllm-origin-native-20261229

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/deploy/test_logprobs.py::test_vllm_origin`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_logprobs.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$PN" -P -B "$LOCAL_WRAPPER/run_vllm_origin.py" --out "$WORK/native"
```

原任务启动脚本：`astra1 logprobs vllm_origin single-GPU wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：274249.0 在 qh04 单张 RTX 4090 上通过原生部署功能测试。普通与流式请求均返回 HTTP 200。两次均答 28622，正确答案为 28782。未判定数值或性能通过。

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra3-ovis16-gemma-native-318115"></a>

### 独立 PyTorch · astra3-ovis16-gemma-native-318115

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_template/test_vision.py::test_ovis1_6`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -Bu "$DIR/runner.py"
```

原任务启动脚本：`astra3 Ovis1.6 Gemma2 native single-GPU template wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：318115.0 在 cscg-qh10 单张 RTX 4090 上通过 Ovis1.6-Gemma2-9B 原生模板测试。Transformers 4.51.3，10,206,910,518 个 BF16 参数均在 cuda:0。可见设备从原文件请求的 0,1,2,3 限定到分配的 0。原图和原断言不变，Swift 与 Jinja 两轮输入 ID、生成 ID 和回复均一致。仅登记原生单卡功能，未验证 Jittor、多卡或性能。 SHA-256 (JUnit) 98ce81291bf6c0c7e63f83e71358c451a8de7d6cd669f5144667bac827b4ac06.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra3-deepseek-ocr-native-20261230"></a>

### 独立 PyTorch · astra3-deepseek-ocr-native-20261230

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_vllm_vlm.py::test_deepseek_ocr`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -B -u "$R/runner/run.py"
```

原任务启动脚本：`astra3 DeepSeek-OCR native single-GPU wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：318831.0，qh04 单张 RTX 4090，DeepSeek-OCR，vLLM 0.29.0，Transformers 5.13.0。原例只打印回复。与 300951.0 的文本重编码相比，第 21 个词元出现差异。 只登记原生功能结果，数值与性能待验证。 JUnit SHA-256 92e640c93de71797054a3a838ee95fe5588a7d6aae6563e79dedeef4c61f7374.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra3-deepseek-vl2-native-20261230"></a>

### 独立 PyTorch · astra3-deepseek-vl2-native-20261230

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_vllm_vlm.py::test_deepseek_vl_v2`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -B -u "$R/runner/run.py"
```

原任务启动脚本：`astra3 DeepSeek-VL2 Tiny native single-GPU wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：318896.0，qh04 单张 RTX 4090，DeepSeek-VL2 Tiny，vLLM 0.29.0，Transformers 5.13.0。318832.0 在预热时误用候选端插值入口。改用原生 timm 插值后，原全文断言通过，回复与 304709.0 相同。退出时有引擎清理警告。 只登记原生功能结果，数值与性能待验证。 JUnit SHA-256 963be3fcc230d066dcf062d3bc39dc4e1bd2e868095f0069c216349825c47cd1.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra3-dataset-pt-native-20261230"></a>

### 独立 PyTorch · astra3-dataset-pt-native-20261230

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/deploy/test_dataset.py::test_pt`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_dataset.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -BuP "$root/native_run.py"
```

原任务启动脚本：`astra3 Transformers dataset native single-GPU wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：318977.0，qh04 单张 RTX 4090。Transformers 5.13.0 以 BF16 加载 Qwen2-7B-Instruct，1,000 条响应均含候选项，514 条文本为空。与此前数据集部署相同，私有协议副本接收 dataset 路由字段，发送时省略该字段。仅登记原生功能结果。JUnit SHA-256 8a2f036648906237585781969f48ad2e33a481c198a5725676b74381a586a143。

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-qwen2-managed-candidate-319117"></a>

### Jittor · astra2-qwen2-managed-candidate-319117

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/general/test_model.py::test_qwen2`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_model.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -Bu "$BASE/run.py" cuda
```

原任务启动脚本：`astra2 Qwen2 managed CUDA candidate`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：319117.0 · qh04 · 1 × RTX 4090 · Qwen2-7B-Instruct · Jittor 托管分配器，参数校验后回退计数为 0。限定配置通过原例。离线解析 ModelScope 和 Hugging Face 分词器，保留 cuda:0、FP32 和 FlashAttention 2 设置。339 个参数均为 CUDA 托管内存，逐张量 SHA-256 与源权重转 FP32 后一致，共 30,462,466,048 字节。仅验证加载，未执行前向或注意力内核。 JUnit SHA-256 ecda01d74fdd4eba9baf0ce0ad4ef6f24b4d9a4f925db4ce3532cb82d6848d6c.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-qwen2-managed-native-319146"></a>

### 独立 PyTorch · astra2-qwen2-managed-native-319146

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/general/test_model.py::test_qwen2`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_model.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -Bu "$BASE/pool-run.py" cuda
```

原任务启动脚本：`astra2 Qwen2 managed CUDA native`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：319146.0 · qh04 · 1 × RTX 4090 · Qwen2-7B-Instruct · PyTorch 局部托管内存池。限定配置通过原例。离线解析 ModelScope 和 Hugging Face 分词器，保留 cuda:0、FP32 和 FlashAttention 2 设置。339 个参数均为 CUDA 托管内存，逐张量 SHA-256 与源权重转 FP32 后一致，共 30,462,466,048 字节。仅验证加载，未执行前向或注意力内核。 JUnit SHA-256 efebd9df8650f91e8dce1640baf4403089d5805d1600b437683d49780966e95c.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra3-padding-mllm-native-282726"></a>

### 独立 PyTorch · astra3-padding-mllm-native-282726

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_padding_side.py::test_mllm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_padding_side.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
timeout -k 10s 14m "$P" -B -u "$LOCAL_WRAPPER/full58/run.py"
```

原任务启动脚本：`single-GPU padding-side native pytest wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：282726.0 在 qh04 单张 RTX 4090 上通过原生 pytest。左右填充各训练 124 步，四次推理各 20 条。Jittor 原例在推理时退出，分段结果另列。

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-astra2-hf-dpo-native-321082"></a>

### 独立 PyTorch · astra2-hf-dpo-native-321082

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/megatron/test_rlhf.py::test_hf`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_rlhf.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -Bu "$DIR/run.py"
```

原任务启动脚本：`astra2 HF DPO single-GPU native wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：321082.0 · qh09 · 1 × RTX 4090 · Qwen2.5-3B-Instruct · Transformers 4.56.2. 原生 pytest 通过。使用离线模型和原数据集，收集后恢复 Slurm 分配的单卡。DPO 完成 100 次更新并保存 LoRA 适配器。1,598 个训练微批次的输入、标签和位置与预处理摘要一致，损失均有限。PyTorch 报告一次检查点输入不要求梯度的警告，21 次记录的梯度范数均为有限正值。仅登记原生结果，跨框架验收待完成。 JUnit SHA-256 683848656a4ebfbed66dc2504125754858886656528566242c4b4649440df742.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-compat6-freeze-lora-vit-native-20270101"></a>

### 独立 PyTorch · compat6-freeze-lora-vit-native-20270101

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · 1 × NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_freeze.py::test_lora_vit`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_freeze.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -B -u "$M/run.py"
```

原任务启动脚本：`compat6 native ViT training wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：324801.0 在 qh04 使用 Qwen2-VL-7B-Instruct（ddf2be4）和 Transformers 5.13.0 完成 5 步训练，训练 38 条，验证 2 条。单卡保护将原例请求的 0,1 限制为设备 0。仅视觉主干启用 LoRA，采样显存峰值为 18752 MiB。仅登记原生对照，未计入 Jittor 验收。 SHA-256 (adapter) ef873146911d009ef23fae4fd52b91a450dcd00adeab15938c59ed20328c3e1c.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-compat6-freeze-full-vit-native-20270101"></a>

### 独立 PyTorch · compat6-freeze-full-vit-native-20270101

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · 2 × NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_freeze.py::test_full_vit`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_freeze.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$P" -B -u "$M/run.py"
```

原任务启动脚本：`compat6 native ViT training wrapper`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

阶段边界：324945.0 在 qh04 使用 Qwen2-VL-7B-Instruct（ddf2be4）和 Transformers 5.13.0 完成 5 步训练，训练 38 条，验证 2 条。单进程双卡自动映射，仅训练视觉主干的 631,183,360 个参数。两卡采样显存峰值分别为 12444 和 11312 MiB。已核四个模型分片及优化器、调度器摘要。反向传播时出现 AccumulateGrad 流不一致警告。仅登记原生对照，未计入 Jittor 验收。 SHA-256 (trainer_state.json) f3b38c9699660b81e18ecaebf38895c9ea6f9aa5feefee33765218c409444985.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-performance-companions"></a>

### 配套性能测量（非官方 pytest）

下列任务局部 benchmark 脚本分别由候选与独立原生解释器执行；它们不是仓内官方测试运行器，本次也未作为可复现工具发布。

| 对应测试文件 | 任务局部工具 | 测量场景 | 候选/原生延迟比 | 峰值分配比 | 结果 / 边界 |
|---|---|---|---:|---:|---|
| `tests/utils/test_teacher_advantage.py` | `bench_teacher_advantage_l4.py` | mask_before_exp_large_finite_padding | 1.009 | 0.520 | 通过; 两个选定 CUDA 辅助场景；峰值等于实测存活基线 |
| `tests/utils/test_teacher_advantage.py` | `bench_teacher_advantage_l4.py` | ignore_nonfinite_padding | 0.890 | 0.618 | 通过; 两个选定 CUDA 辅助场景；峰值等于实测存活基线 |
| `tests/utils/test_multi_teacher.py` | `bench_multi_teacher_l4.py` | scalar_coef | 1.133 | 0.625 | 通过; 三个选定 CUDA 辅助场景 |
| `tests/utils/test_multi_teacher.py` | `bench_multi_teacher_l4.py` | no_teacher | 2.353 | 1.000 | 通过; 三个选定 CUDA 辅助场景 |
| `tests/utils/test_multi_teacher.py` | `bench_multi_teacher_l4.py` | zero_coef | 2.345 | 1.000 | 通过; 三个选定 CUDA 辅助场景 |
| `tests/train/test_rlsd_reweight.py` | `bench_rlsd_l4_v2.py` | full | 2.873 | 0.455 | 通过; 仅四个前向分支；反向性能尚未覆盖 |
| `tests/train/test_rlsd_reweight.py` | `bench_rlsd_l4_v2.py` | mixed | 2.944 | 0.455 | 通过; 仅四个前向分支；反向性能尚未覆盖 |
| `tests/train/test_rlsd_reweight.py` | `bench_rlsd_l4_v2.py` | zero_lambda | 2.935 | 0.455 | 通过; 仅四个前向分支；反向性能尚未覆盖 |
| `tests/train/test_rlsd_reweight.py` | `bench_rlsd_l4_v2.py` | negative_only | 2.180 | 0.455 | 通过; 仅四个前向分支；反向性能尚未覆盖 |
| `tests/megatron/test_ray_gkd.py` | `bench_ray_extract_active_l4_v2.py` | bounded extract-active companion | 2.034 | 0.835 | 通过; 仅限定教师输出提取；完整任务未覆盖 |

这些测量与选定官方节点配套，不增加官方 pytest 通过数，也不表示整行 L4 通过。

