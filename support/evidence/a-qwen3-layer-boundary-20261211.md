# Qwen3-4B：只读分层首差定位

`tests/test_align/test_template/test_llm.py::test_qwen3` 的诊断256229.0使用qh04的一张RTX4090，Job／数字Step均COMPLETED／0:0。Native与Jittor在同一分配顺序运行，保留Swiftff512877、BF16、SDPA、DynamicCache、原预热请求顺序，以及max_tokens128、temperature0的配置；诊断沿此前已验证的缓存路径到约定首差位置停止。

## 先验证观察器

Native两次带观察器运行均逐字节复现253483.0旧logits，两次152份边界数组也完全一致；Jittor逐字节复现253486.0旧logits。前缀、生成配置、缓存类及位置均吻合，候选fallback0。原L1直接复用253416.0／253434.0，不重跑、不重复计数。

保存的Native152份／Jittor76份数组分别为29592576／14796288字节。独立核验全部11089920个保存值均有限且可精确表示为BF16；SHA与清单一致。两端TF4.56.2的Qwen3源文件逐字节相同，SHA为4b95c371。

## 首个差异边界

| 位置 | embedding | 第0个decoder block严格不同元素 | 最大绝对差 | 相对L2 |
|---|---|---:|---:|---:|
| 原37-token prefill | 完全一致 | 40533／94720 | 0.015625 | 0.0028581405 |
| 原82-token缓存步 | 完全一致 | 1434／2560 | 0.015625 | 0.0041694750 |

Native embedding另与精确检查点中冻结token对应的原始行逐字节吻合，Jittor与Native embedding相同。因此当前首差边界在embedding之后、第0块输出之前；尚未确定其中哪个算子导致差异。BF16严格差异本身不等同于数学错误，不据此新设中间量阈值或授予L2通过。

下一阶段已获确认：仅取第0块11份原BF16权重（201861632字节）和37-token embedding做最小复现；每端先要求复现本次整模型首块输出，再观察Norm／QKV／Attention／MLP。入口未就绪前不申请GPU；不加载整模型，不把缩小后的诊断计为原例通过。

本次不新增官方L1/L2/L4或完整节点通过，A38及剩余70不变。原L3/L4不适用边界保留；不认证默认依赖安装或全库。Job15分钟含准备／编译，仅用于调度。

[完整逐层统计、原参考门禁与原件SHA](a-qwen3-layer-boundary-20261211.json)。原始数组与日志留在仓外。
