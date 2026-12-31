# mPLUG-Owl3-7B-241101 独立配置验收

`tests/test_align/test_template/test_vision.py::test_mplug_owl3` · [4733c06b5](https://github.com/King-Wood-Shen/jittor/commit/4733c06b507736ba33283720499ba4fccd2560de) · [JSON](f-astra3-mplug-owl3-profile-20261219.json) · [Swift d625cda33](https://github.com/King-Wood-Shen/ms-swift/commit/d625cda337423f97c569a2fe964f42344dd4a6ea)

原生 276839.0 与 Jittor 277572.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.46.3。Jittor 采样显存峰值为 16,984 MiB，回退 0 次。

原生使用 ff512877。Jittor 在 d625cda33 兼容尚未创建的前向钩子表，使用 4733c06b5 的边界框面积和 PIL 缩放实现及 CUDA SDPA。277453.0 在图像分块时发现外部 einops 无法识别 Jittor Var。独立加载[适配模块](https://github.com/King-Wood-Shen/jittor/commit/4d776348493f1b5c1263430575d1fc4553d7c43a)注册已有后端，CUDA 分块与重复回归通过。默认和 Jinja 模板各完成问候和猫图识别，原回复相等断言通过。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 限定配置

候选兼容未创建的钩子表，两模板的 10 字符回复一致。测试脚本沿用 ff512877。原生 Swift 为 ff512877，候选为 d625cda3。候选的 532 份源码记录中仅 `model/models/mplug.py` 与基准有差异。[双端复核](vision-loader-pairs-20261231.json)记录了文件摘要和请求回执。仅验收上述修复配置一次。保留旧失败，不外推至未修改的加载器，不计模型 L2、训练或性能。
