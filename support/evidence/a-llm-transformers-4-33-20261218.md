# Qwen-7B-Chat · CUDA L1

`tests/train/test_sft.py::test_llm_transformers_4_33` · MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA256 `ec4842aba0f418e9329802be7f67d0ad77c49f7223d0010fd2c93ec15306ddf3`

`Qwen/Qwen-7B-Chat` · `963988d198f3c3fb622a0a0119056873b8ded3bb`

`AI-ModelScope/alpaca-gpt4-data-zh#100` · `30822d2`
`AI-ModelScope/alpaca-gpt4-data-en#100` · `98c70d6`

官方节点名含 4_33。两端实际使用 Transformers 4.56.2，本记录不覆盖 4.33 版本。两端分别核验 31 个模型文件，各在 cscg-qh06 使用一张 RTX 4090。原例与断言未改，每端通过 1 项，无跳过、失败或错误。

| Step | 物理卡 | 运行时 | JUnit 秒数 | JUnit SHA256 | 第 25 步适配器 SHA256 |
|---|---|---|---:|---|---|
| 276880.0 | 4 | PyTorch 2.11.0+cu130 | 49.522 | `6144a3bd245a24b86709cf7d7fdbb4bf0896202aebb5a332cc4c708864ca7f65` | `400f10a0ea0a6a3e2aa04fb03c47dc2e485c099c2b0de86bbf79dab96f158655` |
| 276986.0 | 3 | [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/cab698c1bf8848bbc62ac1bcbfa956b9ca1be769) | 1205.317 | `f58f13f9a7f1b231abd07294109e458533f53da3a10ddcd1f28edf83fb7458e6` | `b7e09985a0f55a5a055910bb0fe1e421fba38e0b9d8266ec5a86951f96225e84` |

设备 cgroup 将进程限制在分配卡内，原脚本设置可见卡后仍然生效。候选先通过独立的缓冲区迁移回归，再跑原例 25 步。官方运行器只收集该节点，准备、调用和清理均通过，后端零回退，532 份 Swift 源码摘要前后一致。辅助步骤 276986.1 归档第 5 步，未使用 GPU。末步适配器哈希来自作业输出清单。候选使用工作线程预取数据。模型代码产生弃用警告。首步梯度范数分别为 0.57757032 和 0.58673936，最终适配器摘要有差异，仅登记功能通过。

`raw.log` SHA256 `6a07dcd202426cceedab79e1a0a339c715c0690c2f1a1fcad9a284b5da37e8ff`
