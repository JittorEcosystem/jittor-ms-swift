# D 组 MaxMemory 原双卡可见交互验收

[中文](d-maxmemory-original-cuda-20261209.md) · [English](d-maxmemory-original-cuda-20261209.en.md)

固定 [ff512877 原函数](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_max_memory.py) `tests/infer/test_max_memory.py::test_max_memory` 在 Native `251944.0` 和 Jittor `251944.1` 各完成原 pytest 1 passed，Job 与两个计算 Step 均为 COMPLETED 0:0。原 Qwen2.5-7B-Instruct、`max_memory={0: "50GB", 1: "5GB"}`、`device_map='sequential'`、两张可见 GPU、默认流式生成和未设置 max_tokens 均保留；输入是完整的 `Hello` 后 `exit`，两侧均返回 `Hello! How can I assist you today?`。

qh04/s1 实配两张 RTX 4090、8 CPU、96GiB。两侧各有339个 BF16 参数、10次实际 logits 前向，全部在逻辑 cuda:0；Jittor fallback 为0。实际 `hf_device_map={"":0}`，第二张卡未承载模型参数或记录到模型前向，候选在其上建立的上下文采样达400MiB。50GB/5GB 是映射预算上限，原 mapper 将整个约14.185GiB模型放入第一张卡；这项验收不代表4090具备50GB显存，也不代表模型在两卡分布计算。可见GPU UUID、实际Step与每卡采样详见[机器可读证据](d-maxmemory-original-cuda-20261209.json)。

精确资产版本 `16c174980d8a1492910551634b4969e69cdc2444` 的四个权重分片共15,231,271,888字节，逐个完整SHA校验通过；config、index和tokenizer与既有冻结小文件SHA一致。权重在本次Job私有目录暂存，Job结束后清理；只保留身份和执行证据，不将过期临时路径当作可复用资产。原测试SHA-256为 `d8acda1a221314da87547b720ac70bc7c3ccc07a534eb0d21baaea448d59dff3`。

首次 `251922.0` 的原CLI已输出有效回复，但只读观察器挂在批量入口，没有读到CLI的 `infer_single` 返回，末尾验收因此失败，未计通过。R2只改观察入口，保持原输入、返回值及断言不变；两端正式复测均记录完整回复并以0:0结束。旧失败原件保留。

Native 使用 PyTorch2.11.0+cu130；候选使用Jittor核心基线 `38696f73a830918593b75053b4a59aa160a46508` 与既有私有补丁 `6fdf2238fe0fa862e9fd7d61fbab21f5f36d724873b76e9dbfcc8baa3bf9c69e`，该补丁仅含之前已审的Reward RMSNorm分派修复，不是新增MaxMemory行为补丁；两侧 Transformers4.48.3。结果限于这些已记录环境，未验默认依赖或核心main。原函数没有独立数值参考断言，本批只授予原交互功能CUDA L1；相同短回复不授予广泛数值对齐。L3无训练/恢复、L4无原例或用户性能阈值，均不适用。

正式Job总23分51秒，含约8分资产准备及冷编译；Native Step18秒，候选Step8分25秒含算子冷编译。500ms采样的首卡峰值分别15,170MiB和15,152MiB，可能遗漏瞬态，仅作排程参考。私有验收回执SHA-256为 `dad96d33f4e6875c41709e0548f8925ebfd8eb5325482d44e5b19cba2658da09`。

本批新增一个完整原函数和一个CUDA L1标识。继[NF4原导出修复](d-vlm-nf4-original-cuda-20261209.md)后，当前D组18个GPU标识中13项已覆盖、5项未完成；另5项CPU-only不补测，官方跳过0。Reward原32768完整候选和新500配对仍在进行；整组目标保持未完成。
