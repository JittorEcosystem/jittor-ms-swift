# Qwen2 加载验证（CUDA 托管内存）

`tests/general/test_model.py::test_qwen2` · Swift `ff512877` · Qwen/Qwen2-7B-Instruct `f2826a00ceef68f0f2b946d945ecc0477ce4450c`

| Backend | Slurm Step | GPU | pytest (s) | get_model_processor #3 (s) | GPU peak (MiB) |
|---|---|---|---:|---:|---:|
| PyTorch 2.11.0+cu130 | 319146.0 | qh04 · 1 × RTX 4090 | 147.135 | 11.874 | 24080 |
| Jittor 2.0.2 | 319117.0 | qh04 · 1 × RTX 4090 | 673.638 | 29.940 | 24080 |

两端均在独立进程运行原始 pytest，单项通过，退出码 0。原生首次尝试 319111.0 因全局分配器缺少设备统计接口失败。319146.0 在模型加载范围使用 PyTorch 局部托管内存池。候选使用 Jittor CUDA 托管分配器，参数校验后的回退计数为 0。两端保留全部权重和官方调用参数。托管内存允许页面迁移，未验证全部权重同时驻留显存。

- L1 通过。离线分别解析 ModelScope 和 Hugging Face 分词器，前两次调用均未加载模型。第三次以 FP32、cuda:0 和 flash_attn 加载模型，配置为 flash_attention_2。设备隔离由 Slurm 控制组、单卡 UUID 和进程内设备数核实。
- L2 通过。三个入口的分词探针均返回相同的五个编号。按源权重名称和形状检查 339 个连续 CUDA FP32 参数，逐个核实托管指针。四片 BF16 源权重共 7,615,616,512 个有限元素。将每个元素的 16 位移至 FP32 高位，低位置零，逐张量生成 SHA-256。两端同步后读取的 30,462,466,048 字节与同一清单逐项一致。
- 原例不执行前向、训练或恢复，不涉及注意力计算正确性。L3 和 L4 不适用。表中第三次调用用时不含后续同步和全量校验。pytest 用时包含校验，显存峰值来自约 100 毫秒间隔的设备采样。没有分别测量托管页迁移、读取及哈希耗时，不能据此推断推理速度。

| SHA-256 | Digest |
|---|---|
| tests/general/test_model.py | `8d3554febad9553322f491b7d8243c6cb5773811bbb61f3d8b65a9b5eaf6a8b7` |
| FP32 manifest | `ad91bad43889a8716dd2fb23ad998be614ebb1027d1ff4811a349a403ee4a5ee` |
| 319146.0 JUnit | `efebd9df8650f91e8dce1640baf4403089d5805d1600b437683d49780966e95c` |
| 319146.0 receipt | `da51f94579c3b781a3c1d2a60863e55021dbc5bbedecd0caf675513ee8b2ed26` |
| 319117.0 JUnit | `ecda01d74fdd4eba9baf0ce0ad4ef6f24b4d9a4f925db4ce3532cb82d6848d6c` |
| 319117.0 receipt | `83b0e8d4edbb9efd10a5ce3d43f747fd3b6d33fe48b0f6ccd82ef904885a907c` |
