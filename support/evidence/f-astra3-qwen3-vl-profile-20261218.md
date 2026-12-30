# Qwen3-VL-4B-Instruct 修复配置

`tests/test_align/test_template/test_vision.py::test_qwen3_vl` · [ff3dc6e6b](https://github.com/King-Wood-Shen/jittor/commit/ff3dc6e6bfc2cb4206beaf2e2ad7190ae149e291) · [JSON](f-astra3-qwen3-vl-profile-20261218.json)

原生 271505.0（qh09）与 Jittor 276128.0（qh06）各使用 1 张 RTX 4090。两端分别通过 ff512877 官方断言，默认模板、Jinja 和 Hugging Face 对同一张 cat.png 的回复逐字相同。Jittor 核验了 12 个模型文件，采样显存峰值 9,148 MiB，回退 0 次。

275795.0 和 275936.0 在拼接位置索引时遇到设备冲突。275897.0 与 276079.0 分别复现 stack 与 cat 的临时张量分配问题。修复让临时张量跟随输入设备，原生 cat 快速路径遇到设备冲突时改走按输入分配的路径。276128.0 先通过双向 cat 设备和数值检查，再运行原始用例。此记录只覆盖修复配置的功能验收，固定版计数不变，跨框架数值和性能仍未验收。

[跨后端复核](qwen3-vl-decode-20261230.json) 显示，三种调用方式在同一后端内的回复一致。原生与 Jittor 的 Swift 和 Jinja 记录均在第 4 个词元分叉。原生选择 31619，Jittor 选择 3265。两端各自的 128 个词元都能无损重编码。固定版离线重建均使用贪心解码。历史日志没有该步的完整分数，尚不能判断分叉原因。
