# Qwen2.5-VL 视觉定位 Notebook CUDA 验收

原 Notebook 推理单元使用 Qwen2.5-VL-7B-Instruct、`swift/test_grounding` adapter 和 BF16。在 adapter 固定的 `AI-ModelScope/coco#2000`、1% 切分和随机种子 42 下，Jittor 与独立原生 PyTorch 分别在单张 RTX 4090 上完成 **20/20** 条推理和 20 张 PNG。保持原流式贪心解码、512 token 上限、坐标正则和绘框调用。逐张检查了 PNG 可读性和原图尺寸。Jittor 后端回退计数为 0。 [固定上游 Notebook](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-vl-grounding/zh.ipynb)

Jittor 从 20 张图解析出 191 个框，原生 PyTorch 从 20 张图解析出 182 个框。4/20 条响应逐字一致，4/20 条坐标列表完全一致。按图片及类别做一对一最大 IoU 匹配，共得到 180 对，其中 141 对 IoU ≥ 0.5、76 对 IoU ≥ 0.95。这些是两种运行时的对照数据。 [机器可读回执](grounding-notebook-cuda.json)

输入组装沿用 Swift 推理入口的参考答案剥离规则。两端均由 Transformers 管理增量解码的视觉位置。候选端使用任务局部 Swift LoRA 加载修复，按新版模型层级映射 392 个 safetensors 键，权重数据 SHA-256 一致。视觉窗口去重只将一维整数元数据移到 CPU，视觉占位检查直接以占位 token 数乘隐藏层宽度计算元素数。模型计算使用 CUDA。 [复现入口](../../tools/task_grounding_notebook_cuda/)

CUDA 支持表记为部分验证，范围为上述推理单元和任务局部运行时。Notebook 训练、默认安装栈和性能待验。原始日志、预测和图片由执行环境保留。
