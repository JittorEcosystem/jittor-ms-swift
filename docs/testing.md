# 测试与验收

[English](testing.en.md) · [README](../README.md)

主机测试只验证静态来源、环境/证据拒绝规则、包边界与工具；不启动 JIT。官方测试入口是真实运行，需要已安装的固定 Swift 源码和完整依赖：

```bash
python tools/run_host_tests.py
python tools/upstream_inventory.py
python tools/check_support.py
python tools/support_matrix.py
python tools/run_upstream_tests.py --backend jittor --device cpu --suite sampler-contracts --output "$STATE/official-jittor.json"
# Run in the independent oracle environment:
python tools/run_upstream_tests.py --backend torch --device cpu --suite sampler-contracts --output "$STATE/official-torch.json"
```

可重复 `--node tests/<file>::<node>` 精选官方节点。保持官方测试原文；依赖缺失、收集错误、全 skip/xfail、backend 身份错误、源码差异或 fallback 均不算通过。执行器清理 pytest 环境注入并关闭自动插件加载，强制离线；有模型的官方测试须事先缓存资源。CPU/CUDA 执行入口不授予相应芯片支持；ROCm/Ascend 待专用执行器验收。

运行器核对实际 Swift 完整文件集合和配套版本，前后均检查；不能用同版本号、测试目录副本或 PyTorch 自己对自己冒充 Jittor。原始 JSON 用新外部文件保存，拒绝覆盖。

父进程探针不能证明每个测试/worker 的设备。支持升级还要求每个节点完整 setup/call/teardown 真实通过、独立 oracle、数值断言审查以及双方逐节点张量驻留 trace。通用官方 runner 不伪造这些 trace，所以其成功结果不能直接升级硬件支持。详见[support 记录](../support/README.md)。

[主仓历史报告](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/docs/results/2026-10-15-swift-trainer-installed-source.md)保留其 `606b602e…` 测量基线：tiny Llama FULL SFT 三步在 CPU/CUDA 的有界 L3，模型族 1/222、Trainer 1/13、task 1/5。不是本仓当前核心 pin、不是新运行，更不是全库支持。历史 Swift 自带 LoRA 与本仓 Trainer `tuner_type=lora` 也不能混同。

本地 `tool-contracts` 场景只覆盖受控 fixture 与工具负向测试，作为维护记录保留，不代表官方工作流验收。

**代表配置验收**：每项任务在运行前选择当前硬件可执行的代表脚本、模型/checkpoint、dtype、device、容差及目标验收等级，并与相同配置的独立原生 PyTorch 参考比较。指标任务可不涉及模型/checkpoint，但须声明具体指标、输入和状态。无需跑通整个目录的所有脚本或模型；未选择或缺少硬件的配置保持未验证，不记为失败，也不阻塞已选代表配置的验收。通过结论仅覆盖记录的配置，不外推其他模型。“部分”表示任务覆盖范围有限，不表示代表配置验收失败。

## 固定训练协议（从主仓迁入）

完整数值协议由本仓 `tools/training/` 和 `tools/run_training_protocol.py` 维护；不依赖主仓测试目录，也不复制测速入口。`benchmark.py` 仍负责测速；本协议检查同权重、种子 0/7/19、完整请求梯度和三步参数轨迹。主机契约通过不代表数值或硬件验收。

```bash
# 在干净的本仓 checkout 中，使用 Python 3.11 与 C++ 工具链：
python tools/provision_training.py --state-root "$STATE/training" --run
# 已配置好独立环境时：
python tools/run_training_protocol.py --oracle-python "$ORACLE_PY" \
  --candidate-python "$SHIM_PY" --upstream "$UPSTREAM" --wheel "$WHEEL" \
  --device cpu --output "$STATE/evidence"
```

`support/training-protocol.json` 固定上游和 core/compat 源码。候选必须分别从固定 Git 提交安装 `jittor` 与 `jittor-compat`，不能用无法证明来源的 editable 安装。执行器拒绝相同解释器、旧输出目录、缺失依赖和来源不符；缓存按两侧隔离。CUDA 需另行配置真实工具链和设备；ROCm/Ascend 尚未接入该协议。每日 CPU workflow 执行完整协议，并在失败时保留外部日志；首次迁移尚未重新执行数值验收，状态为 `unverified-after-migration`，不更新支持页为通过。

**代表配置验收**：每项任务在运行前选择当前硬件可执行的代表脚本、模型/checkpoint、dtype、device、容差及目标验收等级，并与相同配置的独立原生 PyTorch 参考比较。指标任务可不涉及模型/checkpoint，但须声明具体指标、输入和状态。无需跑通整个目录的所有脚本或模型；未选择或缺少硬件的配置保持未验证，不记为失败，也不阻塞已选代表配置的验收。通过结论仅覆盖记录的配置，不外推其他模型。“部分”表示任务覆盖范围有限，不表示代表配置验收失败。

离线汇总也会重新读取 candidate 环境中实际安装的 Jittor、jittor-compat 元数据和
RECORD，核对全部记录的文件哈希，并匹配本次集成提交固定的框架版本。请连同证据保留
candidate 环境；环境缺失、空回执或安装内容变化都会被拒绝，不能仅凭 JSON 声明验收。
