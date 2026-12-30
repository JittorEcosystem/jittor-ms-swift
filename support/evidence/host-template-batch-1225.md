# 模板处理器测试 · 主机 L1

使用 Jittor 2.0.2 和 Transformers 5.13.0 在 CPU 上离线运行官方 pytest 用例。仅加载处理器所需文件，保留原测试源码和断言。未申请 GPU，未计入完整验收，独立原生对照待补。

首轮 12 项通过 8 项。补齐原模型配置代码后，复测 4 项通过 3 项。安装 qwen-vl-utils 和 decord 后，最后 1 项通过。复测排除了此前所有通过项。12 项的准备、调用和清理阶段均通过，无跳过。

- [tests/test_align/test_template/test_deepseek_v4_flash.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_deepseek_v4_flash.py) · SHA256 `996131ed8489cc1d609fde5717928619c862858d3d4fa8b7b4e1a00b8e19e44d`
- [tests/test_align/test_template/test_template.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_template.py) · SHA256 `324d05c50facca40a0f9f65ce92844ed74a04cb14cea3cd8b17650d1ee8fc338`

## host-b41a06ac46d7

JUnit SHA256 `b41a06ac46d73e37eb785346c119ee4c1bbe5cd9c4362380437efefcd2009eaa`

JSONL SHA256 `e268be8e96d5ac212ee28c8c7212bbd681134188b60efa454905db4e07fa6309`

- `tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_thinking`
- `tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_reasoning_effort`
- `tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_generation_prompt`
- `tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_chat_mode`
- `tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_tool_call`
- `tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_tool_call_keeps_history_thinking`
- `tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_parallel_tool_calls`
- `tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_is_text_only`

## host-ac1391a6e63a

JUnit SHA256 `ac1391a6e63af0f4d73d8a9c4a92a66186cdb989f3123e1f06e63747f90c4160`

JSONL SHA256 `59aeb44310d68ec1d369b06e3333ecc4c619b2ad04f461422d63472ed1f076c5`

- `tests/test_align/test_template/test_template.py::test_deepseek_v2_5`
- `tests/test_align/test_template/test_template.py::test_qwen2_5_math_reward`
- `tests/test_align/test_template/test_template.py::test_deepseek_v3_1`

## host-3f8df5296984

JUnit SHA256 `3f8df5296984562b39f8a52d975f0cace5b9a14d0cbe53acc8f55399905cffa0`

JSONL SHA256 `6a6dcebc0be29c2cb3ab8037c236e32cf62d405e31a2827e591b58fa90622b06`

- `tests/test_align/test_template/test_template.py::test_preserve_thinking`
