# 昇腾源码选择与受控复核

公开依赖锁定 Core `ece4bfbc`。以 `507742d6` 为旧公开基线，对照 Git 树和归档内 3,472 个文件。两版涉及 253 条路径，其中 6 条与独立厂商配方的 23 个文件重合。厂商包单独核对 Git bundle、前置提交的祖先关系、树和 23 份源码的 SHA-256。文件级清单见 [selection-v2.json](../support/ascend-source-audit/selection-v2.json)。[原审计](../support/ascend-source-audit/initial-v1.json) 仅保留当时的适用范围。该检查允许显式选择独立配方，不能证明两套 Core 功能等价，也不增加设备通过项。

## 历史核验的两个范围

在普通检出中执行 `python tools/check_support.py` 可核对源码清单、历史结果和 v2 复核摘要。该摘要来自对三份原件的独立回读。它绑定历史文件长度与 SHA-256、旧主机计数、失败进程的退出及清理状态、输出位置摘要和实际测试汇总。命令明确报告本次未打开受控原件。

公开的历史结果仅将三处本机路径替换为路径摘要。清单中的 `public_results_sha256` 校验公开副本，`historical_results_sha256` 继续标识原始归档。受控复核必须使用原件。

有权访问原件的复核者可运行 `python tools/check_support.py --require-originals --evidence-root "$DIR"` 或设置 `JITTOR_MS_SWIFT_EVIDENCE_ROOT`。目录内应有 `historical-support-results-7dd.json`、`host-pytest/actual-process.json` 和 `host-pytest/stdout`。指定目录时始终读取三份原件，缺少、被替换或内容不符都会报错。只指定 `--require-originals` 且未提供目录时，v2 检查拒绝通过。旧 v1 格式保留读取原始位置的行为。避免向仓库提交原件、日志和凭据。

`support/source-qualification.json` 将旧结果与待验源码分开。两种复核均保留旧进程的失败结果，当前版本的通过数仍为零。新验收须单独记录实际执行和源码身份。
