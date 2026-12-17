# InternVL3.5-HF 原例一致性 CUDA L1

固定ff512877节点 `tests/test_align/test_template/test_vision.py::test_internvl3_5_hf` 的原SDK/HF文本相等断言已在259309.5通过：1 passed、0失败/错误/跳过，1张RTX4090、零fallback，原函数、helper、图片、BF16、配置与128token上限不变。完整Native253447.0直接复用。

**该L1仅证明原SDK/HF一致性断言。生成质量和Native数值仍未通过。** 相同1297个SDK输入ID下，Native正常描述小猫、生成87token；候选生成128token，开头为重复的“light”，首token为4145而Native为785。候选两条路径输出相同不代表正确回答，也不替代.01/.01数值对拍。只增加该节点候选L1；L2/L3/L4和完整节点计数均不增加。

BF16 LayerNorm无梯度分派修复后，完整视觉第0层恢复稳定；正常FA2路径使原层超差从4元素降为0。随后259257.1在首个GQA decode触发扩展C++shim的Tensor::transpose占位方法。私有MODULE加载入口此前只接入FA2低层ELF，遗漏标准loader的packed I/O依赖。补齐现成同版本双ELF及标准_make_official_backend(low,root,packed)，不改公共Tensor/CUDA数学、不重复KV头、不缩小模型或原输入。

259309.1独立Native和259309.2候选以原尺寸1297token prefill／首decode做BF16 GQA数值门槛：都稳定，原.01/.01全部通过；这些为明确的合成诊断值，不冒充官方输入。259309.3受影响的真实视觉层仍零超差、完整重复及分解逐位一致。门槛后同一分配立即跑未改动原例259309.5，实际7216次FA2命中，进程仅当前一套core，无miss/cast。753参数本批只重核元数据，实际值桥复用258387.4。

145afbb/C617是私有集成快照，默认安装未认证。69文件、90030146字节原件逐文件SHA256验签并仓外保留。旧失败保留，后续只补数值与发布缺项，不重复已通过L1。见[结构化证据](b-hf-original-consistency-l1-20261212.json)。
