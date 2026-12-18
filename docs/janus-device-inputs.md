# Janus CPU 输入设备分配（显式启用）

该 API 为真实 CPU Native／Candidate runtime 提供 Janus 图像生成的输入设备分配兼容。它固定 Swift 4.5.2、Transformers 4.57.6 与原 attrdict 2.0.1 的源契约。默认 unset／0 时不导入适配模块、不注册模板；普通适配模块导入也不导入张量库。API 本身不授予模型、设备或官方节点通过资格。

配对运行器可在各自真实 SDK runtime 启动前设置 `JITTOR_SWIFT_JANUS_DEVICE_ALLOCATIONS=1`。runtime 使用 `jittor_ms_swift.janus_inputs.janus_device_allocations(device='cpu')`，在 `janus_device_frontend` 中记录实际安装 RECORD／PEP610、版本、源 SHA、AST、调用与恢复事实。不要同时手动嵌套此 context；重叠租约会被拒绝。该入口目前仅接受 CPU。

原 Janus 与 Janus-Pro 分别使用 `deepseek_janus`、`deepseek_janus_pro` 两个 Swift public registry entry。API 独立复制各自原 metadata，仅修改 `template_cls`；Pro 的原 prompt 不会替换成非 Pro prompt。派生实例按实际 `template_meta.template_type` 和 owned class 核验，兼容 Swift 的原 metadata deepcopy。`registered_template_types`、`registry_entries` 与每次调用的 `selected_template_type` 保留实际路由事实。

适配严格绑定原 `deepseek.py` 的 SHA `907075f50ab1f660dbf7a59d3a0fbd7319948c4c438b39a2a7cf122ea971548a`、38,334 B。原 generate 中恰好两处零缓冲 `.cuda()` 分配变为 `.to(input_ids.device)`；逆 AST 必须与原函数完全相同，原 `__class__` cell 保留。非图像生成分支继续调用原方法，零参数 `super()` 语义不变。

模型、完整 prompt、循环、CFG、KV cache、softmax／multinomial、解码器和断言保持原实现。该 API 不选择模型或验收规模，也不改变 576-token 默认值。配对运行器可以按用户授权采用完整的 36-token／96px 图像配置，但必须分别记录实际模型、输入、配置、完整生成与解码结果。缩减规模或 Host 合约检查本身均不能替代完整匹配的 CPU Native／Candidate 节点证据；历史 NPU 结果也不转为 CPU 资格。

进入 scope 时，API 按原 attrdict 2.0.1 精确源哈希检查实际安装文件，仅在缺失时临时提供 `collections.Mapping`、`MutableMapping`、`Sequence`，导入真实 attrdict，退出时按所有权恢复。两份 registry entry 在正常或异常退出时独立恢复；foreign entry 保留，仍由本 lease 所有的另一 entry 继续恢复。`registry_entry_restored`、`registry_restored`、`collections_aliases` 与 `lease_released` 记录实际退出结果。已创建的适配实例只能在当前进程的活跃 scope 中生成图像，不能借旧实例跨进程或跨租约执行。

SDK 不创建、替换或屏蔽公共 Torch／JIT API，不提供空 timm／torchvision 包，不覆盖其实际 forward，也不压制依赖警告。真实 timm、torchvision、Janus 源码和原模型需各自具备正确来源及所需 API；Candidate Core／compat 的实现与安装身份应单独核验，包括真实依赖使用的 JIT overload 声明语义。该 API 不宣称默认 SDK 依赖闭包、通用数学或性能等价、全模型或 support 场景资格。

`tests/test_janus_inputs.py` 和 `tests/test_janus_input_runtime.py` 使用 stdlib／AST／明确的 Host fixtures 检查精确逆 AST、两种真实模型路由及 prompt、源篡改、原 super closure、registry 生命周期、异常、重叠、外部所有权和默认关闭选择器。它们不构造模型或调用张量计算。Host 执行结果与实际源码、安装来源及完整 CPU 场景执行分别留存；Host 结果不能替代模型、设备、数值或节点验收。
