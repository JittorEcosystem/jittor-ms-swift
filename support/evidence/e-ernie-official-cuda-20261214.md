# ERNIE 模板官方单例：CUDA 适配验收

- 固定上游：`ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，`tests/test_align/test_template/test_llm.py::test_ernie`；原测试文件 SHA-256 为 `4c12e194ea80fff13ba45d69593945917b0b4521526e082832488ba0fe036327`。
- 原配置：`PaddlePaddle/ERNIE-4.5-0.3B-PT`，固定 13/13 模型文件；原测试先用 Swift 模板推理，再用 Jinja 模板推理，断言两次响应相等。保留原 pytest 入口和断言。
- 独立原生参考：Job/Step `248023/248023.0`，`cscg-qh04`，一张 RTX 4090，物理 UUID `GPU-3c43713b-3ee9-956f-d6cd-95e55d2cdfea`；原 JUnit 1/1 通过，Job 与 Step 均为 `COMPLETED 0:0`。原 JUnit SHA-256：`99f1ff8f13c6877a0d4ccf24f6e05c1344d2858148ca9856ea7689d9166d1689`。
- Jittor 适配原例：Job/Step `262373/262373.0`，`cscg-qh04`，Step `AllocTRES=gres/gpu=1`，同一物理 RTX 4090 UUID（物理索引 1，cgroup 可见索引 0）；固定 Jittor/compat 源码提交 `4b92e2e735942dc234b80c2c058a1092a4bfe7fb`。原 JUnit 1/1 通过，fallback 前后均为 0，同 UUID 采样峰值 1584 MiB，Job 与数字 Step 均为 `COMPLETED 0:0`。JUnit SHA-256：`b1652b06ecd08263ddd694d1c12b52df53737b1f5a3aed0b4ce1b485cf98556d`；官方 JSON SHA-256：`c3045997eac4d4d56a598f9d3013ff10bb60cd0ff94e57d571ec474a98c02442`。
- 失败保留：先前适配 Job/Step `262297/262297.0` 在 pytest 前因私有诊断产生的字节码文件污染固定源码清单而失败。禁用字节码写入并重核精确清单后，受控补测仅执行缺失的适配原例。

范围：固定仓库原例的两模板响应相等断言和真实 Jittor CUDA 执行已通过。原例没有训练、checkpoint 或加速声明；独立逐 token 数值重放和性能比较未运行，也不记作通过。原始日志、显存采样、Slurm 与私有验收回执由 E 组在仓外保存。本页只授予这个 node ID 的固定模型、源码、运行时和单卡配置，不外推其他 ERNIE 模型或整组支持。
