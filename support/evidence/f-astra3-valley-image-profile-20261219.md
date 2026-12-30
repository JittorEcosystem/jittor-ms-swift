# Valley-Eagle-7B 独立配置验收

`tests/test_align/test_template/test_vision.py::test_valley` · [d043d7ae3](https://github.com/King-Wood-Shen/jittor/commit/d043d7ae3c8a65c776ee024a3deae3e41a64449f) · [JSON](f-astra3-valley-image-profile-20261219.json)

原生 277521.0 与 Jittor 277776.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.55.2。Jittor 采样显存峰值为 18,618 MiB，回退 0 次。

图像节点使用 Valley 17e564db1 和原始猫图。两端的主模型、SigLIP 和 Qwen2-VL 辅助快照清单逐一相同。早期传输超时后改用分块传输并保留视觉塔原始目录名。277590.0 在旧版注意力注解处缺少 DType，使用 d043d7ae3 后注解检查通过。Jittor 关闭可选 FlashAttention 扩展。默认模板两轮问候与图像回复在两端一致。该用例无文本断言，也没有调用 Jinja。视频节点未重跑。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。
