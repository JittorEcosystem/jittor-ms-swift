# D 组 Qwen1.5 GPTQ 原两提示完整 L2

官方节点：`tests/test_align/test_template/test_llm.py::test_qwen1_5`，上游 ff512877。

复用原官方 pytest：Native242461.0、候选244340.0均为1通过、0失败、0跳过，各完成四次CUDA推理。原函数依次执行默认与jinja模板，不包含MiniMind的文本相等断言；验收保留原断言。

新候选255918.0使用单张RTX4090（qh04物理1，逻辑cuda:0），完成原20/43token两提示的完整FP16前向。每组151936个last-token logits与独立Native244952.0逐位一致，全部有限；原atol=0.01、rtol=0.01不变。168个真实GPTQ量化层、50个CUDA参数、745个CUDA buffer，48次真实官方Flash调用，fallback为0。57项SiLU CUDA门禁通过，包括梯度、极值、autocast与18项冻结组件。

精确模型为Qwen/Qwen1.5-0.5B-Chat-GPTQ-Int4，revision 1f356c3c37d8d887f177adb4432743f20ad394ad。权重SHA256为f91df20a46835c4544005b2c40f49aa11982039478a17cf85dde5c93daea643b。两组数组SHA256分别为697eedbbe947231bf9653bdfd88a03713177d7cd2b8d589d8bc6a7586197c1ae、f1756812578eab370884b421cbcfa1e900891e896d92ad811bbb183d891ebb7d。

限定配置：任务私有qwen15-silu-unified-1adf60-20261211-r2核心，继承已验证ATen同序mean、CUDA rsqrtf和RMS；官方FlashAttention060c9188/Cutlass dc481792，FP16/head_dim64/sm89、UNFUSE_FMA、不启用fast-math。SiLU通过统一CUDA opmath修复中间舍入，保留梯度与autocast规则。只对记录的配置验收，不扩展默认安装或性能结论。L3不适用；未要求L4性能阈值。此前失败证据保留，已通过原例及Native不重跑。

[机器可读证据](../support/evidence/d-qwen15-original-l2-20261211.json) · [私有核心补丁](../support/evidence/d-qwen15-silu-unified-20261211.patch)

服务器独立核验：support-unit-sol-d/evidence/qwen15-silu-unified-20261211/job-255918/jittor/root-independent-complete-node-audit.json。核验直接读取两侧数组、检查全部元素与实际文件字节，并核对原JUnit和CUDA设备日志。
