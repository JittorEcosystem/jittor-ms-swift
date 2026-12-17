# 四项 Swift CUDA 前向原例：受控独立数值验收

[中文](c-swift-forward4-l2-cuda-20261208.md) · [English](c-swift-forward4-l2-cuda-20261208.en.md)

固定 MS-Swift 4.5.2 ff512877。原生 PyTorch 在 prepared-model 边界导出一次真实初始化的可训练适配器参数；Jittor 在首次适配后前向之前回放相同名称、形状和 dtype 的参数。两端复用同一冻结 StructBERT 模型/分词器资产，保留原精度、算法、值及断言，显式将模型、输入和适配器放到 CUDA。本次数值对照共享初始化，不检验两框架 RNG 序列是否逐位相同。

四项原例的 setup/call/teardown 在双后端均通过，各 Step 在 qh04 使用 1 张 RTX 4090，比较操作数均为 cuda:0。24 对捕获操作数在独立原生参考的 rtol=1e-5、atol=1e-8 下全部通过，最大绝对差 7.152557373046875e-7；初始化文件哈希及参数名清单一致，候选 fallback 为 0 → 0。仅建立此受控前向配置的 L1/L2。原例不训练/恢复，也未要求性能，不记 L3/L4 通过。

此前各自初始化的运行及其激活后输出差异原样保留，不改记为通过。当前默认固定版本、BF16 重载、meta 卸载和完整 C 组目标均继续开放。

| node ID | PyTorch Step | Jittor Step |
|---|---|---|
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_lora_forward` | 247146.0 | 247166.3 |
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_prompt_forward` | 247146.1 | 247166.4 |
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_restuner_forward` | 247146.2 | 247166.5 |
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_side_bert` | 247146.3 | 247166.6 |

Actual Jittor source `1da1b1c5e1b572493fd71e52b61f7ff863c2e98a`; declared recipe `2656f4954c50a72e751c86ab014083036d97bcd0`.

[Evidence / 证据](c-swift-forward4-l2-cuda-20261208.json) · [Fixture / 夹具](../../tools/unit_swift_forward4_cuda_l2/run_gpu_fixture.py) · [Comparator / 比较器](../../tools/unit_swift_forward4_cuda_l2/compare.py)

原生端：设置 `C_GPU_SHARED_INITIALIZATION_MODE=capture`，将 `C_GPU_SHARED_INITIALIZATION_DIR` 指向新的输出目录；对表中每个 node 分别运行公开夹具 `--backend torch --node NODE --output REPORT`。完成后将初始化文件设为只读。候选端：设置 `C_GPU_SHARED_INITIALIZATION_MODE=replay`，使用同一初始化目录，改用 `--backend jittor`；每项分别指定 `C_GPU_PLACEMENT_TRACE`。运行 `compare.py --native NATIVE_REPORT_DIRECTORY --candidate CANDIDATE_REPORT_DIRECTORY --output COMPARISON_JSON`，报告/轨迹文件名采用 `CASE-official.json`、`CASE-placement.jsonl`。固定后端环境与离线资产解析器是调用前提，设备夹具不包含完整私有调度环境。

此处梯度对齐不适用：原例只比较适配器激活切换下的推理 logits，没有 loss/backward/梯度断言，输入为不可微的 token ID 与 mask。
