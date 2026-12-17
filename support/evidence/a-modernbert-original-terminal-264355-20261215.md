# A 组 ModernBERT：264355.0 首错与恢复条件

原例 `tests/train/test_cls.py::test_bert` 固定 MS-Swift ff512877，Candidate 源码/compat c9f110a。264355.0 在 qh06 实际使用1张 RTX4090，GPU UUID见机器回执；Step运行7分04秒，终态 FAILED3:0，未开始原测试收集与训练，不授L1/L3/L2/L4。

本次独占缓存冷编248个core单元完成，公共 tensorboard 工厂实际返回 tensorboardX 的真实写入器并生成事件文件。首错是 pytest_sessionstart 导入 ModernBERT 时缺少 `flash_attn.layers`。独立 Native263929.0 已通过，实际 attention 为 SDPA；Candidate环境没有真实FlashAttention安装，但公共shim发布了Flash包与版本元数据，Transformers因而进入额外导入分支。不能把这次失败误记为数值差异、OOM或训练失败。

Mac独立核验12份原件、共3674797字节的大小和SHA均匹配。缓存物理归档约58.8MiB，但 `libcuda_extern.so` 的RPATH仍引用原作业 `/dev/shm`；归档明确标记 `blocked_scratch_ELF_reference`，不宣称跨作业加载或缓存命中，不再次盲目恢复。

最小公共配置方案已提出，尚待本对话最新AGENTS方案确认：让任务显式选择不发布bundled Flash包及元数据，默认行为保持原样，与Native的无Flash/SDPA环境一致；不改上游源、原测试、SDPA数学、990microstep、248更新、五checkpoint和最终推理。不采用任务私有 monkeypatch。方案确认前生产源码未修改。

A组仍为GPU43完整／65剩余、CPU14／22完整通过。原生Goal界面仍blocked，本窗口已按最新用户授权恢复执行；状态分别记录。[终态与归档证据](a-modernbert-original-terminal-264355-20261215.json)。
