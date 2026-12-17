# FA2 显式 SRC 有限组件发布同步（2026-12-16）

公共核心修复已通过 [PR18](https://github.com/King-Wood-Shen/jittor/pull/18) 合入 cuda `0d92c923943ac3887c3dc9ccfe2ee5133bb3eb5d`，tree `f178eb2efc4e3f3eb6334503459e12413bef88b3`。本记录只同步已有验收与发布身份，不改变 downstream 依赖 pin，不认证默认安装，不新增 MS-Swift 完整官方 node 或 L1 计数。

复用 `268225.0` 的两个正式 Jittor/compat 节点：BF16 head64/head128、输入 `[1,2,8,D]`，原 forward 与 q/k/v gradient 数值断言 .03/.03，JUnit 2P0skip。这些不是新的 Swift 官方 node。

`268806.0` 在单张 RTX 4090 上验证显式官方 SRC 的八种 BF16 forward 几何，head64/128；关闭、启用、恢复只读 launch 观测的三个独立过程共 24 次执行。独立实际 QKV float64 参照 .03/.03 超限为零、最大绝对误差 0.006955146789550781；三阶段保存数组有 80 次逐位自对照。真实 q1 长 k 路径观察到 split-K>1 与 combine，没有强改 heuristic；覆盖非等长右下 causal、非 causal 负控及不对称 window。fallback=0。它不是旧 HF 完整模型执行路径的追认，也不证明私有八种几何的 backward。

边界严格限于上述 BF16 head64/128 与实际几何，不推广为所有形状、dtype、六个外部 API、完整模型 L2、训练 L3 或性能 L4。此前失败与未完成阶段保留。详情与原件哈希见[结构化证据](../support/evidence/b-fa2-bounded-src-publication-20261216.json)；原日志、资产、缓存及受绑定的加载回执保留仓外。
