# 现代 processor 单测依赖配方

`jittor-ms-swift-modern-unit-recipe==0.1.0` 是独立的依赖配方发行包，模块为 `jittor_ms_swift_modern_unit_recipe`。它仅提供版本声明和不导入框架的 `check_versions()`，不提供 SDK、运行时 hook 或私有适配器，也不代表官方文件、数值或设备已通过。

该项目配合仓库显式 `--profile modern-processor-only` 使用，只覆盖声明的四个完整官方 processor 文件。现代九包依赖与 Hub1.5.0 写入真实 Requires-Dist，TRL固定0.26.2，Swift仍指向固定ff512877源码。默认根项目及其 Transformers4.57.6/PEFT0.17.1 配方保持独立。

由任务协调者在新的前缀中正常安装：其父环境须没有 Jittor 或旧 `jittor-ms-swift`，先从已验证的真实 VCS checkout 安装 Core/compat C1，再正常安装本项目构建的 wheel 与所需 vision 依赖，并执行完整 pip check。不能继承旧集成包、忽略依赖或改写 METADATA。`jittor==2.0.2` 本身不证明 C1；执行器仍验证本地来源锁、真实 VCS/RECORD 和26份源码。源码/host/包检查不替代随后原完整文件的实际运行。
