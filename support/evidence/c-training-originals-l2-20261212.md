# C组官方训练原例：CUDA L2验收与已发布核心绑定

- 状态：限定GPU验收及已发布核心绑定已核实。本报告记录验收及已发布core；下游发布以包含该文件的main提交和外部C板账为准。
- 上游：MS-Swift 4.5.2 / `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`。
- 运行时：真实基线 `17197d85732019a0f947324830fb3e249afdf8fd` 加 dirty source bundle `702c3349906152bc298a8ae4faec1bdc41bfffcc424593b710f52de896a4f208`。基线不是本次修复提交；限定 CPU 资格见下文；真实核心修复提交现已核实绑定。
- 配对结构化证据：[JSON](c-training-originals-l2-20261212.json)。原始失败与未合格观察记录继续保留。

| 官方 node ID | 本轮 Step / 实际设备 | 独立原生参考 | 本轮已验证范围 |
|---|---|---|---|
| `tests/train/test_pt.py::test_pretrain_minimal` | `258905.3` / 单张 RTX 4090、`cuda:0` | `252257.4` | 原始断言；两步完整训练 L2/L3，fallback 0 |
| `tests/train/test_sft.py::test_lora_sft_minimal` | `258905.4` / 单张 RTX 4090、`cuda:0` | 训练 `253685.1`；推理 `253806.1` | 原始断言；两步完整训练及原 checkpoint 推理 L2/L3，fallback 0 |

原模型 `Qwen/Qwen2-0.5B`、原数据集配方与 `max_steps=2` 保持不变。按已批准的匹配捕获协议复用独立原生初始状态、实际 batch 和 dropout；每项有 336 份可训练参数、291 份底座状态。完整训练 summary 均为 `complete=true`、训练与优化器步骤 `[1,2]`、`failures=[]`、pytest exit 0。整数 token IDs/labels 不适用输入梯度；未把整数输入制造为可微输入。

仅用单线程 NumPy/stdlib 复核归档真实数组：两项每步各 336 份参数均相对前一状态变化，336 份梯度、672 份优化器矩全部有限；336 份计步分别精确为 1、2。PT 两步实际 loss 为 1.2333197593688965、2.1531383991241455；SFT 为 0.9947755932807922、2.081549882888794。L3 依据完整状态轨迹，不由 exit 0 推断，也不要求不同 batch 的 loss 单调下降。

SFT 原推理完整返回一条结果，实际调用为 1 次 prefill + 11 次 decode。所有 12 次真实输入、返回词表 logits 与 KV cache 数值对照通过，非文本相同替代。实际生成配置为 greedy（`do_sample=false`）、`temperature=1`、`max_new_tokens=131045`、`num_beams=1`；没有把保存参数中的 64 误作有效配置，也没有人为缩短生成。

既定数值口径不变：BF16 `rtol=0.016, atol=1e-5`；FP32 `rtol=1.3e-6, atol=1e-5`；TF32 关闭、BF16 reduced precision 与 Split-K 关闭。原断言和所有先前失败保留。127 项 compat、14 项 native 回归通过；真实 K11/L23 dW 各重复 3 次逐位吻合原生，仅为原语回归，不额外计官方节点。

两条原例均无性能断言或阈值，L4源码不适用。既有L1及SFT251923.0的L3保留，不重复增加。登记保留原82条执行及performance，新增2条共84，C35、完整204/CUDA103、L1=129/L2=72/L3=4/L4=20。下游发布以包含本证据的main提交为准。

C 组当前责任是 **103 条追踪标识 = 原 33 项 GPU 复用 + 新 2 项 GPU L2 + 63 项 host 原记录 + 5 项官方跳过**。35 项适用 GPU 的本组验收范围已闭合；这不等于 103 项全部在 GPU 运行或整库支持，也不等于发布完成。

归档 SHA256：`25438974b0c8f7b2610d794eedd59ee214273d211471ae63a0d5d902ac41eac3`，248 个文件校验通过。完整 JUnit、训练／推理 summary 和受理回执 SHA 见 JSON。复查触发条件：实际核心提交或 dirty 源码变化、捕获协议／数值容差变化、模型或依赖配置变化。

## 公开复现边界

本轮两条记录的 `public_reproduction_command` 均为空。现有通用公开运行器按 `compatibility.json` 强制使用旧核心 `4b92e2e735942dc234b80c2c058a1092a4bfe7fb`，没有认证本轮新运行时，也不会重放私有 exact-assets／matched-training／inference 捕获协议。因此不将该命令列为本轮已认证复现入口。实际归档 pytest CLI 保留在 JSON；私有插件仍明确标记未公开。此元数据校正不改变原始断言、CUDA 设备、数值容差或已验收 L2/L3，也不修改全库固定版本或公开运行器。

本轮为 source702（65 文件）重新验收：`258905.1` 原生共享脚手架 67 项、`258905.2` Torch/SiLU 脚手架 41 项均通过；`258905.3/.4` 在单张 RTX 4090 通过两项完整 L2 和 SFT 全部 12 次实际推理。数组 L3 重新核验新归档，旧 `258372` 接受记录继续保留，既有 127 compat / 14 native 与 K11/L23 结果仅按原适用范围复用。发布准备基线为 `b2eba963e9a2b96a84fb7597f330e7e093f4f5d4`；实际捕获时下游 `a4dd1ecd16cce0bfc137f757942e59ddbb0f543f` 不变。release0be 的限定 CPU 资格已单列于下文，host C++ 失败保留；真实核心修复提交已发布，不能复用旧 258448 状态声称本轮发布通过。


真实核心SHA已发布并绑定：GPU Job258905实际测试65文件source702，归档25438974…；66文件发布候选0be另由三处既有disabled0的AST等价与原断言CPU夹具证明绑定，CUDA/C++字节相同，不把旧GPU原件改绑为0be实跑。release0be限定CPU阶段已完成：native259526.1（98pass/44skip/1xfail）、focus259591.1（159pass/0skip）、Torch259591.2（230pass/1skip）、structure259591.4（1743pass/4skip）、packaging259591.6（包检查及仓外安装core selftest与core/compat backward），均为CPU计算，无条件GPU通过计数。Host C++259591.7保留2失败：有意CPU-only构建缺桥接CUDA架构，发生在client编译前。255417.3的ABI14/dispatch7只按相同header与未变函数复用，不冒充当前b7整文件实跑。原259068失败smoke、.45取消、KI-TEST-020均保留。Core commit仍为bb35b7f56d9d3bbc18c0c55988281c4b8f7b1721，不宣称整个框架全绿或默认安装支持。


验收登记：真实核心[bb35b7f56d9d3bbc18c0c55988281c4b8f7b1721](https://github.com/King-Wood-Shen/jittor/commit/bb35b7f56d9d3bbc18c0c55988281c4b8f7b1721)已正常发布，66源文件逐项对齐。已追加两条当前执行，原82历史及performance不变，共84条；C35、完整204/CUDA103、L1=129/L2=72/L3=4/L4=20。实际GPU source702不改绑成source0be实跑。核心发布完成，下游发布以包含本证据的main提交为准；默认pin和别组记录未改。
