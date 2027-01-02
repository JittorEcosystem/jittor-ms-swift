# Qwen2-Audio 的 HF 输入接口

此兼容层只声明 Swift 4.5.2 与 Transformers 4.57.6 的输入格式适配。原 Swift
ModelMeta 的 `transformers>=4.45,<4.49` 条件和原警告保持；新增 SDK 适配范围不表示
该旧条件已满足，也不授予整个 SDK、模型或设备资格。

Swift 的原 Qwen2AudioTemplate 继续执行原 `_encode`、完整音频加载及 Whisper
Torch 特征提取。SDK 通过 Swift 公开的 `register_template(..., exist_ok=True)`，
在显式运行上下文中暂时注册原模板的子类；原类和原 `_data_collator` 不修改。
子类按 HF Processor 的整数规则扩展编码后的音频占位，同时对齐 labels、loss_scale
及已有 token 级 mask。原提示词文字、完整 WAV、特征张量、模型、AvgPool、attention、
cache 和原断言保持。批次 padding、position_ids 和 cache_position 仍由后续原流程构造。

对 429 个有效特征帧，HF 的规则得到 215 个卷积位置、107 个音频 token。
原 36-token 编码因此扩展为 142 token，生成器自然以扩展后的长度建立 cache_position。
已正确展开的区域不再展开；0/多段音频和不同长度分别处理；不一致区域、过早构造的位置
字段或未支持的版本明确拒绝，不裁剪 mask。

`jittor_ms_swift.audio_inputs` 的普通导入不导入 tensor 库或改模板注册表。实际入口
`qwen2_audio_processor_inputs()` 必须使用真实安装 wheel 中的模块，模块本体 SHA/长度
须匹配其 owning distribution 的 RECORD，PEP610/METADATA/RECORD 身份记录在结果中。
直接从未安装 checkout 导入的模块不能进入该上下文。Native 仅消费纯输入前端时，默认
SDK 的 Core 依赖闭包不得宣称满足；独立小 wheel 方案也必须由同一源码标准构建，不能手改
已产工件的 METADATA。

上下文保存原 TemplateMeta 对象，只在其副本上替换 template_cls；并发/嵌套 lease 最后
退出时通过公开 API 恢复原对象。子类调用原 `_encode` 一次；缓存版本添加输入适配标记，
避免旧 tokenization cache 隐藏新接口。异常恢复不能覆盖独立的外部注册。fork 子进程不
继承父进程的活动注册，需在自己的已核运行边界重新进入；spawn 的原早期运行门禁保持。

纯 host 测试只验证输入与注册契约。真实原 Processor、左右 padding 的原 collator、
generation prefill/decode 和完整官方 App 必须由 Root 在新源码/真实安装/即时认证后验证。
本次旧 Native 在模型语言层失败，不能复用为完整场景通过；下一实际运行需要两条新完整臂。

公共 runtime 仅在 `JITTOR_SWIFT_AUDIO_INPUTS=1` 时显式启用。未设置或 `0`
保持原 yield，不导入此 SDK 模块、不注册模板；其它值明确报配置错误。两臂真实任务
manifest 必须声明同一个 selector。启用记录保留 selector、模块、真实安装 owner、
精确版本与注册恢复状态。
