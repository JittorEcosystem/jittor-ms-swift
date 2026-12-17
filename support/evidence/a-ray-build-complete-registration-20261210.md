# A 组 Ray teacher-output：完整验收补登记

`tests/megatron/test_ray_gkd.py::test_build_per_sample_teacher_output_uses_raw_input_length` 的既有 CUDA 原例和返回值已于此前发布；完整验收清单仍漏列本节点。本次重新校验原始文件 SHA、源码身份及实际返回值，补登记一次，不新增 GPU 运行。

Native `190689.51` 与 Jittor `190689.52` 在 qh08 各使用一张 RTX 4090，原例三阶段均通过。两份追踪保存了完整 `[1,5,3]` float32 logprobs 和 int64 indices，实际均为 `cuda:0`，30 个值全部一致；Jittor fallback 0→0。两侧各 532 个 Swift 源文件的运行前后清单一致。

原例固定 `raw_len=5`、`topk=3`，只构造教师输出并断言形状及 `labels is None`。没有训练状态，L3 不适用；没有原始或明确节点专属的性能要求，L4 不适用，不授予性能通过。沿用已发布的[原件与适用性审查](a-ray-build-retained-20261208.md)及仓库范围规则。

A 组完整 CUDA 节点由 **35 增至 36**；CPU、已发布执行批次与 L1/L2/L4 等级计数均不变。历史文档所述“计数不变”描述的是当时审查，本次补登记以去重清单为准。限定历史 `507742d6` runtime 和私有 CUDA 驻留观察器，不证明当前默认安装、完整 Megatron 训练、CP>1 或 A146 全组完成。原测试和生产代码未改。

[结构化证据与原件 SHA](a-ray-build-complete-registration-20261210.json)。原日志和张量追踪继续留在服务器。
