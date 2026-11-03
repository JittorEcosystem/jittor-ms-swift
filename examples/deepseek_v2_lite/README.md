# DeepSeek-V2-Lite 历史配方

[English](README.en.md) · [迁移说明](../../docs/legacy-migration.md)

`legacy-sft-cuda.json` 保留成功作业 `140827` 的参数，`sft-input.jsonl` 为原两行合成输入。这是供审查移植的历史配方；尚无读取此 JSON 的运行器，占位符不会自动展开。

| 占位符 | 显式提供的内容 |
|---|---|
| `MODEL_DIR` | 符合记录 revision 和四个 shard 哈希的完整本地模型 |
| `RECIPE_DIR` | 本示例目录 |
| `RUN_DIR` | 仓库外新的输出目录 |
| `LEGACY_OBSERVER` | 审查移植后的证据 callback；当前未迁入 |

先完成 observer 与配套源码审查，再提供执行入口。删除 callback 参数后不能沿用原验收；不为运行旧配方修改正式版本锁或来源检查。
