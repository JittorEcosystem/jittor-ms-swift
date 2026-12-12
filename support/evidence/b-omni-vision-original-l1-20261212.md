# Omni 原例 CUDA L1

固定节点 `tests/test_align/test_template/test_vision.py::test_qwen2_5_omni`（ff512877）已在候选 258356.4 按原断言通过，实际 1 张 RTX 4090，1 passed / 0 skipped、零 fallback。完整 Native 256447.0 直接复用。

原请求保持 Qwen2.5-Omni-7B 966424e7、原图、128 token、temperature=0、seed=42。默认及 jinja 两套问候与图片请求均完整执行；四个输入 ID 序列长度为 20/771/20/771，四个生成序列长度为 9/25/9/25，全部与 Native 逐 token 相同，四段文本亦相同。图片回答均为“这是一张小猫的图片。小猫有着灰色和白色的毛发，大大的眼睛和可爱的表情。”

保留 audio=True、talker 与 FP32 token2wav；五分片完整加载，2447 个原参数均在实际 cuda:0，1346 个 thinker BF16、293 个 talker BF16、808 个 token2wav FP32 的数量及元素数均严格匹配 Native。这里只证明驻留与 dtype；尚未授予全部参数实际值的逐元素对拍。未修改原函数、helper、配置、断言，无 forward hook 或运行时数学覆盖。

修复补齐非工厂委托、完整 cat、标量边界 arange 与 stack 的设备归属。最新 19 项控制在修前有 5 项失败，Native 258356.2 与修后 258356.3 均 19 通过、零跳过，候选零 fallback。旧 256664.1、256684.4、257912.4、258313.4 失败保留；见[既有组件和边界](b-omni-placement-components-20261212.md)。

本次仅增加该 node 的候选 CUDA L1。候选树 1130e545/C617 是未完整发布的集成快照，不是已认证的默认安装版本；独立 logits 数值 L2、默认安装与完整节点验收仍缺。文本/token 一致不替代 .01/.01 数值对拍，不增加 L2/L3/L4 或完整节点计数。

完整归档 74 文件、1285728 字节已逐文件验签，原始日志仓外留存。采样进程峰值下界 22658 MiB（含上下文），仅作排程参考，不是精确峰值或 L4。见[结构化证据](b-omni-vision-original-l1-20261212.json)。
