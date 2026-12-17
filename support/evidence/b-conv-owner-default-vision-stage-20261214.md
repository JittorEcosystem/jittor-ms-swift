# 公共 Conv 默认策略：原 pixels 完整 vision24 限定阶段

固定 MS-Swift `ff512877` 的 `tests/test_align/test_template/test_vision.py::test_internvl3_5_hf`（`OpenGVLab/InternVL3_5-1B-HF`）。Step **262862.0** 在 qh04 一张 RTX 4090 上 COMPLETED/0:0，Job108秒、Step107秒；耗时仅供调度，不授 L4。

候选私有源码 tree `3810fd6c0eb2542101a4ad8a48d366103d9565dc` 的公共 Torch 默认 benchmark=False 已按 owner 持久传递给真实 Conv 构造和 JIT。此次没有显式调用 benchmark 设置器；运行前后 Torch=False、Native=-1，两个实际 `cudnn_conv_op` 日志均 captured_policy=0/effective=0。这证明本次默认策略执行，不认证默认安装或所有卷积形状。旧默认失败 `262353.1` 和显式设置器通过 `262800.0` 均保留各自范围。

保留原 `[5,3,448,448]` BF16 五 tile pixels、436 个实际 CUDA BF16 参数、完整24层视觉塔和原 final LayerNorm，未绕过 patch Conv。436参数实际值与 checkpoint 逐位核验，FP32聚合 SHA `3f132f38c08d8bc8cc9637b346ec53770b8b530e8aca534b015097715519b492`。

两次 `[5,1025,1024]` BF16 输出各10,496,000字节，与复用 Native259411.1 全部逐字节相同，包含 signed zero，差异字节／元素／原.01/.01超差均0；两次输出也相同。raw SHA `b2bb0e11b1f625065cb20d446461e678dc6731ad8c6033300ce344714a034f45`，FP32 SHA `90893e57850d92670577e3350396dd7a8a1b5c54450b1d1893a3cafd8a7b716f`。48次FA2命中、miss/cast为空、fallback0，保留匹配SDPA路径，不据此认证其他默认attention路由。

新真实 GPU core SHA `25405832c8bc34de868e72d7b3036096d5ed52d27e7b5ffc35b9e7ee94a7a137`；新FA2通过正常CPU编译，并在本Step核对22项布局、9个header、实际符号provider和仅当前core映射。原公开 plain BF16 head64 varlen forward＋qkv VJP 数学 helper通过，容差.03/.03不变；SRC装饰的官方框架测试node未执行，不能改记其通过。完整Jittor-home、Torch-runtime和外部FA2归档完成；不泛化可迁移安装认证。

**范围只有完整视觉组件。** 没有 projector、语言塔或完整生成，不授整模型L2、官方等级或完整node计数。此tree仍未发布，源码库存、默认core pins和安装支持不变；Linux结构与私有wheel安装自测虽已通过，stock wheel基线比较和继承Mac导入门禁仍未闭合。

独立CPU审计 SHA `59a7044a021ba094b3f55e0cf869d50fb0b1b981d7f769eb94d83604748b6b77`；双读manifest SHA `fd0dfb20b687cf8fb784660c548fc158391558dfff0284c3d8786d2abac2d4be`。原数组、日志、权重、缓存留仓外。详见[结构化证据](b-conv-owner-default-vision-stage-20261214.json)。
