# InternVL3-HF L2

固定 MS-Swift `ff512877` 的 `tests/test_align/test_template/test_vision.py::test_internvl3_hf`，原模型 `OpenGVLab/InternVL3-1B-hf`。候选 **263720.0** 在 qh07 使用 **1 张 RTX 4090**，COMPLETED/0，18 分22秒；263720.1仅做0GPU元信息读取。复用原 L1 `262271.2`、Native 原文本 `248972.0` 以及完整 Native 数值 `263001.0`，没有重跑已验收参考。

**本次限定源码的完整推理 L2 通过。** 原图片、提问、BF16、128-token 上限、默认 attention 路由及 SDK/HF 文本相等断言保持。无观察器完整生成、return-only 控制和 root capture 全文一致，且 SDK/HF 均与 Native 全文相同。两条路径各90次原始 forward，均覆盖151674词的完整输出 logits：SDK361、HF362个输入／输出／返回数组通过既定 `atol=.01, rtol=.01`；实际最大绝对差均为0。未强制参考tokens或缩小原例。

733个实际 CUDA BF16 参数、938193024个元素逐项匹配原 checkpoint，候选 pure、numeric 与 Native 的参数值摘要相同。两条原 FP32 RoPE[32] buffer 均非零并逐位 Native 相同。独立核验重读两端全部封存数组的 SHA、shape、dtype，复核真实返回IDs及SDK映射控制；零回退。峰值分配2420018176 B、保留2522873856 B，仅用于调度，未授L4。

候选私有源码 tree `546bf4d9bbff5687e9d4178dccdcca6b78fc2040`，真实GPU core SHA `9b6f7fc9250acd173b86c5fba6abeec18d55b10cc7f20412494b43b55e5e45e1`。公共 FA2 split-KV 路径保持原分块算法，并在正常构建中移除 `--use_fast_math`、保留 UNFUSE_FMA 与精确除法；当前ABI／布局及head64/128数学辅助核验通过。数学辅助核验不冒充被跳过的官方数学节点。原263001候选失败、263470第三次decode超差及后续首差诊断均保留。

仅增加该精确节点的一个CUDA L2阶段，L1已登记不重复增加；完整节点、L3/L4与默认安装计数不变。核心源码尚未发布为可安装commit，发布门禁仍需完成，因此不认证默认pins。未逐项核对KV内部或证明全部外部pointer写入安全。原日志／数组／权重／缓存留仓外，见[结构化核验](../support/evidence/b-internvl3-hf-original-l2-20261214.json)。
