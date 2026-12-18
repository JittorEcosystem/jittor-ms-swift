# Janus-Pro-1B 图文交互

`tests/test_align/test_template/test_gene.py::test_deepseek_janus_pro_gene` · [083b8b716](https://github.com/King-Wood-Shen/jittor/commit/083b8b71634227671d3f375f8284a753a0362a2e) · [JSON](f-astra3-janus-profile-20261218.json)

原生 275389.0 和 Jittor 275928.0 各使用 1 张 RTX 4090，核验 8 个模型文件及 OCR 原图。向 ff512877 原始交互入口输入下列请求、图片路径和退出命令。两端均返回“语音”，JUnit 各 1 项通过。Jittor 在 qh06 采样峰值 4700 MiB，回退 0 次。

275784.0 记录了 PIL 图像被当作张量读取 shape 的工作线程异常。修复配置保留 meta 权重处理并将 PIL 缩放分派至 Pillow。275830.0 的像素及 CUDA 张量回归通过，随后编译超时。275928.0 复用扩展缓存完成交互。原用例没有答案断言，仅记录图文交互完成。未验收 OCR 正确性、文生图、数值或性能。

`<image>Read only the first heading in this image.`
