# D 组 SGLang：交互与完整批量原函数

[中文](d-sglang-pair-original-cuda-20261209.md) · [English](d-sglang-pair-original-cuda-20261209.en.md)

固定 [MS-Swift ff512877 原测试](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_sglang.py)，只补候选缺项并复用已核验原生结果。两个原函数在独立Python/Slurm Step内顺序完成，JUnit各1 passed，Job与两个计算Step均COMPLETED 0:0。

| node ID | 原生复用 | 候选计算Step | 原工作量与输出 |
|---|---|---|---|
| `tests/infer/test_sglang.py::test_infer` | `241860.0` | `251808.0` | 原`Hello\nexit\n`输入、stream=True、max_new_tokens=2048；10次CUDA前向，原流7个chunk、无None，非空回复“Hello! How can I assist you today?”，finish=stop |
| `tests/infer/test_sglang.py::test_engine` | `241859.0` | `251808.1` | 原完整20会话执行两次、max_tokens=1024；118次CUDA前向，实际20+20个结果，全部正常stop、无丢失；两次分别7和5条非空续写，其余28条空回复 |

保留原会话内的gold assistant，非流式文本是会话续写；原件含不准确的历史描述，本批不计事实或内容质量通过，也不追加非空断言。原生只打印两轮各前5条，不声称原生全部40条的文本/概率对齐。交互原例单独验证原输入得到非空问候后退出。原测试、输入数量、生成上限和原断言均未改。

qh04/s1实配1张RTX4090、8CPU96GiB，两Step均物理GPU3、逻辑cuda:0。每个实际模型worker的170个打包BF16参数全部位于CUDA，实际logits为CUDA float32，全部128次前向的worker fallback0。沿用[已验证单卡适配](../../docs/cuda-evidence/sglang-demo-201406.md)和[原流式节点](d-sglang-stream-original-cuda-20261209.md)的私有Jittor/compat2.0.2 site、SGLang0.4.6与Transformers4.51.1；tensor-native attention、pytorch采样及串行调度条件保留。默认context_length=None、模型上下文32768、mem_fraction_static=0.88均未缩减。模型及原CSV SHA与前批相同，运行中重新核验；回执保留真实worker、输入和返回字段证据。

Job19分03秒；交互Step14分37秒含冷编译，批量Step4分26秒复用本Job独占缓存。500ms进程树采样峰分别22,228和22,742MiB，可能遗漏瞬态，仅用于排程。独立输出/logits数值L2未测，原函数无数值参考断言，不新增矩阵；无训练/恢复，L3不适用；无原例/用户性能阈值或性能声明，L4不适用。默认依赖栈未验。[机器可读验收](d-sglang-pair-original-cuda-20261209.json)列原始哈希，完整私有回执SHA-256 `10959be083cdaca3abb2f0e3b8a23e70610c4b3d795b3f2e43f32175c27e69f1`。

本批新增2个CUDA L1和2个去重完整原体记录；加上此前原流式SGLang节点，三条推理函数功能范围均已覆盖，原ARC-c评测仍缺。当前D组18个GPU标识中11项已覆盖、7项未完成，另5个CPU-only不补测，官方跳过0。Reward8,192块质量不覆盖默认32,768块；NF4旧候选虽完成量化和pytest，但持久产物缺量化状态，仍未验收。整组尚未完成。

D original NF4 export: native243388.0 / candidate251853.1; complete state restored, CUDA L1 +1, current D12/18GPU scopes covered,6remaining. [Evidence](d-vlm-nf4-original-cuda-20261209.md).
