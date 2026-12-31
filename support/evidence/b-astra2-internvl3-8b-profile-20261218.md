# InternVL3-8B 单卡修复配置

[原例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py#L205) `test_internvl3_8b` · [回执与摘要](b-astra2-internvl3-8b-profile-20261218.json) · [掩码实现](https://github.com/King-Wood-Shen/jittor/commit/849ddeddccfd4391557eac7bab9f0e10abb6331f)

原生 PyTorch 249391.0 与 Jittor 277208.0 各用一张 RTX 4090，Transformers 4.46.3，BF16。两端各通过 1 项，跳过 0 项。Jittor 的 685 个参数张量均在 CUDA，后端回退为 0。框架报告的分配峰值分别为 16,607,407,616 和 16,103,408,640 字节。

原生沿用既有 pytest 导入补全。候选由 pytest 插件提供脚本主入口的导入和日志对象，原测试文件、默认与 Jinja 模板、种子 42、温度 0、128 个生成词元上限和原断言保持不变。离线代理两次返回原始 cat.png。两端四次调用的输入长度依次为 46、1349、46、1349，生成长度为 9、33、9、33。输入及生成 ID 均逐项相同。JSON 中每列摘要基于无空白的 UTF-8 JSON 整数数组。

旧候选 251371.1 虽满足模板间相等断言，每次却在首个词元后输出 127 个空格。277058.0 只改变单查询解码时可见的历史键，前三个 ID 从 [108386, 220, 220] 恢复为原生的 [108386, 6313, 104139]。277138.0 的启动部署覆盖了预置文件，指纹检查中止。277208.0 在原工作树快照 d6523308 的部署源中替换 FlashAttention 兼容文件，核验实际加载摘要后通过。

本记录单列该配置的原例功能和生成结果。固定版计数不变，未比较全词表 logits，未测性能。

## CUDA v2 复核

原生 249391.0 在 qh04、候选 277208.0 在 qh11，均使用一张 RTX 4090。默认模板和 Jinja 的带图追问均得到相同的 48 字符回复。保留离线频率差异。[原始日志与 JUnit 摘要](vision-template-pairs-1231.json)支持上述限定配置的原例验收，仅计一次。保留此前失败，未计模型 L2、训练或性能。
