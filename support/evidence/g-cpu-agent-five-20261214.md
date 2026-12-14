# G 组五项 Agent 模板 CPU 原例

固定上游官方节点：`tests/test_align/test_template/test_agent.py`。本轮复核保存的原始 JUnit 和退出码，五项均为 1/1 通过、失败/错误/跳过均为 0；没有重跑已通过用例。各原例使用 `TransformersEngine(..., load_model=False)`，分配 GPU 数为 0，不计 CUDA L1。当前任务私有源码 `e2fc9bb1faceba2ae97aedf26603d24bc17de114` 的测试文件 SHA-256 为 `7f87f11a4d876f041b70348d91ed327fcb791d4c83d08fd9024c39174fc1570a`，原断言保留。

| 官方 node ID | JUnit SHA-256 | 结果 |
|---|---|---|
| `tests/test_align/test_template/test_agent.py::test_deepseek_v3_1` | `df46f7e09ffb96a23de1ff0a47ad0bd95a813c4c0d40bc60e600cefc3e633227` | 1/1, exit 0, GPU 0 |
| `tests/test_align/test_template/test_agent.py::test_deepseek_v4` | `2923f441c572234cf8f704d83378a06fe8fbb4518f2c86599c57e4c085a4c0fa` | 1/1, exit 0, GPU 0 |
| `tests/test_align/test_template/test_agent.py::test_glm4_7` | `b782a769668876326fcd0956a4ab176c99075e5871b52854c093ba6e4cd7629d` | 1/1, exit 0, GPU 0 |
| `tests/test_align/test_template/test_agent.py::test_seed_oss` | `1960fece430daa27b7a72a5e12630ee1495f0c0a87649ac42e36e048cc7fe7da` | 1/1, exit 0, GPU 0 |
| `tests/test_align/test_template/test_agent.py::test_standalone_tool` | `985249668bc1ea4e444b22e4b467155e381edac0994c72d7e883948057074da9` | 1/1, exit 0, GPU 0 |

前三项及 standalone_tool 的测试函数在保存运行所对应源码与当前任务私有源码间未改。`test_seed_oss` 保存目录含早期失败尝试；本次只采用修复后的 `official-junit.xml`（SHA-256 `1960fece430daa27b7a72a5e12630ee1495f0c0a87649ac42e36e048cc7fe7da`）与 `exit-after-separated-preprocess.txt`（0）。修复仅涉及 Seed-OSS 模板处理，原断言未修改。

原始运行回执与 JUnit 保存在 G 工作器的 `evidence/g-agent-*-cpu-original-20261211/` 及 `evidence/g-standalone-tool-original-cpu-pure-torch-v2-20261210/`；本轮逐文件重算 SHA 并写入 [逐项核验 JSON](g-cpu-agent-five-20261214.json)。此页登记的是限定 CPU 主机验收，不证明模型推理或 GPU 支持。
