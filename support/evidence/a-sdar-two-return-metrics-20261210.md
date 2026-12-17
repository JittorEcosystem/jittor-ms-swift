# A 组：两条 SDAR 原例返回指标补齐

固定 MS-Swift `ff512877` 的下列两条原例已补齐返回指标 L2。既有 CUDA L1 与张量对照继续复用；本批没有修改生产数学、上游测试、输入形状、beta 或容差。

| 原例 | 原配置与补齐范围 |
|---|---|
| `tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss` | 4×6、float32、原 mask、teacher=student、beta=5；1 个实际 loss 与 4 个实际返回指标 |
| `tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate` | 2×3、float32、原全一 mask、student=0、teacher=0.5、beta=1/10；2 个实际 loss 与 8 个实际返回指标 |

独立 Native 的已完成采集来自 `253361.0`：两条原 pytest 各自完成，合计 2 passed、pytest exit 0，3 次函数调用的结果已保存。该作业随后在无关的启动预检阶段失败并温和结束，根作业为 FAILED 143:0、Step 为 CANCELLED 0:15；仅复用已完成的数学参考采集，未将整项作业改记为通过。既有原例 L1 `190689.26` / `190689.27` 保留。

最终 Jittor `253395.0` 在单张 RTX 4090 上 COMPLETED 0:0，根作业亦为 0:0；原 pytest 2 passed，无失败、跳过或 xfail。Torch 命名空间归属 Jittor、CUDA 已启用；输入与 loss 都验证为 float32 / `cuda:0`，前后回退计数均为 0。Native 使用 Torch 2.11.0+cu130；候选为 Jittor 2.0.2、源码提交 `20a684b22332f1909e89b0ac3b0a485d46274238`（核心基线 `14ddb23eb445ad1a2b6192ecd3e5276df7beee78`）。两次运行各使用一张同型号 GPU，不授予跨卡性能结论。

复用旧冻结输入桥接代码，并逐项核对函数实际收到的 student、teacher、mask 与保留的 Native 原件。3 个 loss 和 12 个指标均满足预先冻结的 `abs(candidate-reference) <= 1e-5 + 1e-5*abs(reference)`，本次最大绝对差为 **0**；shape、dtype、device、mask、零结构及 gate active ratio 均保持正确。指标覆盖 `sdar/gate_mean`、`sdar/gate_active_ratio`、`sdar/teacher_gap_mean`、`sdar/loss`。原零 loss / gate=0.5 断言与高 beta 单调性断言全部通过。

启动失败历史保留：`253361.0` 的缓存预检继承 Native 启动路径，误导入已安装旧包；改为无 site 的标准库校验。`253368.0` 因运行时生成器覆盖 sitecustomize 中的输入桥接入口，输入设备守卫失败（2 failed，未采到返回值）；改在运行时准备完成后的 pytest 调用阶段激活同一份桥接代码，并在函数执行前核验桥接状态和 CUDA 输入。两次失败均未计为通过。最终观察器只读取输入/返回值并原样返回原函数结果。

这两条原例不请求 backward，也没有模型、优化器、checkpoint 或性能断言，故 L3/L4 按源码不适用，不增加梯度或性能支持。只新增两条完整 CUDA 验收记录；既有 L1/张量 L2 汇总已含它们，不重复累加等级计数。当前默认依赖 pin 不同于本批固定源码，默认安装及完整清单仍未验收。[公开字段](a-sdar-two-return-metrics-20261210.json)；原始输入数组、日志、设备 UUID、JUnit 和校验原件仓外保留。
