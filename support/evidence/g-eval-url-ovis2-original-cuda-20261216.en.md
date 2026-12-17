# Group G official CUDA acceptance

The upstream revision is `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`. Both official pytest cases retain their original inputs and assertions. PyTorch and Jittor each used one RTX 4090. Each of the four official steps exited 0:0 and recorded one passing case in its original JUnit report. Acceptance covers the recorded single-GPU configuration and the applicable scope of each official case. [中文](g-eval-url-ovis2-original-cuda-20261216.md)

<a id="eval-url"></a>
## ARC evaluation over a live URL

PyTorch step `250713.0` and Jittor step `262326.0`. The Qwen2-VL-7B-Instruct workflow completed all 3,548 ARC requests, including 1,172 Challenge rows and 2,376 Easy rows. Accuracy was 69.05% for PyTorch and 69.13% for Jittor. Peak physical GPU memory was 16,742 MiB and 17,147 MiB, respectively. These measurements describe the accepted run. [Official case](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/eval/test_eval.py)

<a id="ovis2"></a>
## Ovis2 inference through vLLM

PyTorch step `262967.0` and Jittor step `263051.0`. The official cat image and assertion on the first 200 response characters were preserved. Peak physical GPU memory was 14,866 MiB and 16,158 MiB, respectively. The original Jittor JUnit SHA256 is `9fff9177a36e0c3f1f9f42d9a37aeaba5f76cd062b3a1bf26aef1ff2251d9f32`. [Official case](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)
