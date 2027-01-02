# 显式 CPU AWQ 适配入口

私有验收进程先启用已安装的 Jittor independent torch namespace，再显式调用
jittor_ms_swift.awq_jittor_cpu.install_awq_jittor_cpu()。只有已发布的真实
TorchNamespace 和 CPU 路径能启用此后端；普通包导入不会加载 tensor 库，
Native PyTorch 调用不会加载 Jittor。冻结的 Swift 源码保持原样。

后端保留原 AutoAWQ GEMM int4、group 128 打包布局，沿用 AutoAWQ 解包函数，
用 Jittor matmul 与 autograd 执行 CPU 计算。scales 和 bias 按已观察的 Native
IPEX 模块先转换为 BF16；整数缓冲保持原值。训练先行与新实例推理先行的
bias 生命周期差异显式保留。此入口不提供或声称使用 IPEX 数值实现。

必须正常安装并核验真实 AutoAWQ、Transformers 和 PEFT 依赖与来源；
现有验收使用保留原 Requires-Dist 的私有 AutoAWQ GELUTanh 兼容提交。
此源码提交尚无新的有限数值、完整模型或配对验收结果，不增加通过计数。

## 生命周期

在专用 CPU 候选进程中显式启用。重复调用会重新检查运行时和两个替换对象。结束后调用 `uninstall_awq_jittor_cpu()`，只恢复本次仍持有的对象。检测到外部替换时会保留对方的对象并抛出异常。GEMM 校验失败时仍恢复调用前的版本，并把校验异常传回调用方。请等所有使用者退出后再卸载。
