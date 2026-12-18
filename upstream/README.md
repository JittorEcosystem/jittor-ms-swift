# 官方输入 / Official inputs

[ms-swift 4.5.2 @ ff512877](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。完整 tests 与完整 swift 包静态副本，原始 Apache-2.0 许可证见 snapshot/LICENSE；全部字节由 lock.json 绑定。Swift源码放在snapshot/source，仅作注册表和安装身份检查，不能作为运行库导入。

Complete official tests and static Swift package sources are hash-locked. Keep original notices and Apache-2.0 license. The runner executes a test-only external copy, checks installed package identity and never imports the source reference. Default suites are selected subsets, not full-library acceptance.

`test-assets.json` 单独锁定原测试需要、但未纳入不可变 snapshot 的三个官方 Ray GKD YAML；原始字节存于 `test-assets/examples/ray/gkd/`。来源仍为同一 ff512877 提交，记录原路径、Git blob SHA1、SHA256 和现有 snapshot/LICENSE 的 Apache-2.0 身份。执行器只为选中的使用者复制这些数据及 LICENSE 到外部测试根目录，执行前后复核；不执行 YAML、不引入 Swift 源码路径、不改变原测试或补齐 Ray/Megatron 依赖。

`test-assets.json` separately locks three original Ray GKD YAML inputs absent from the immutable snapshot. Their original bytes are under `test-assets/examples/ray/gkd/`, bound to the same ff512877 commit, upstream paths, Git blob SHA1, SHA256 and the existing Apache-2.0 snapshot/LICENSE. Only selected consumers receive these data files and LICENSE in the external test root, with before/after verification. This does not execute the YAML, add a Swift source import path, change tests or satisfy Ray/Megatron dependencies.
