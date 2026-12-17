# G 组 CUDA 官方原例验收

上游固定在 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`。下列两个官方 pytest 用例均保留原输入与断言。PyTorch 与 Jittor 各用一张 RTX 4090，四个正式 Step 均以 0:0 退出，原始 JUnit 各通过 1 项。验收限于记录的单卡配置和官方用例的适用范围。[English](g-eval-url-ovis2-original-cuda-20261216.en.md)

<a id="eval-url"></a>
## ARC 在线评估

PyTorch Step `250713.0`，Jittor Step `262326.0`。Qwen2-VL-7B-Instruct 原流程完成 ARC 的全部 3,548 条请求，包括 Challenge 1,172 条和 Easy 2,376 条。PyTorch 准确率为 69.05%，Jittor 为 69.13%。物理显存峰值分别为 16,742 MiB 和 17,147 MiB。准确率和显存仅供本次验收参考。[官方用例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/eval/test_eval.py)

<a id="ovis2"></a>
## Ovis2 vLLM 推理

PyTorch Step `262967.0`，Jittor Step `263051.0`。保留官方猫图输入和响应前 200 字符的断言。物理显存峰值分别为 14,866 MiB 和 16,158 MiB。Jittor 原始 JUnit SHA256 为 `9fff9177a36e0c3f1f9f42d9a37aeaba5f76cd062b3a1bf26aef1ff2251d9f32`。[官方用例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)
