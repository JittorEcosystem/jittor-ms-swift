# 隔离安装与版本检查

根项目保留公开默认依赖。开发配置由 [版本声明](../jittor_ms_swift/_recipes.py) 和 [源码选择器](../tools/materialize_recipe.py) 共同决定。工具使用 Python 3.11。它只生成项目，不修改当前环境。每次把项目生成到仓库外的新目录，再在独立前缀中正常安装。例如，下面的命令使用已核验的本地 VL 源码和 wheel。

```sh
python tools/materialize_recipe.py --profile cpu-vllm029 --backend jittor \
    --core "$CORE_REPO" --swift "$SWIFT_ARCHIVE" --vllm-wheel "$CPU_WHEEL" --output "$STATE/project"
python -m pip install --dry-run --report "$STATE/plan.json" "$STATE/project"
python -m pip install --report "$STATE/installed.json" "$STATE/project"
python -m pip check
python -I -c 'import jittor_ms_swift as sdk; print(sdk.__version__, sdk.check_versions())'
```

两次解析使用相同的 CPU wheel 来源和约束。如果默认包索引没有所需的 CPU 构建，请为两条安装命令同时指定已核验的 wheel 目录。核对两份报告、实际安装的 `direct_url.json`、版本和文件。生成目录包含本机地址，不要分发。默认配置可用 `--core` 和 `--swift` 提供具有锁定摘要的公开归档。省略时使用固定的公开 URL。

| 配置 | 来源与范围 |
|---|---|
| `default` | 与根项目共用依赖声明。公开 Core 和 Swift 各有独立的归档摘要 |
| `cpu-quick-teacher-math`、`cpu-quick-teacher-math-extended`、`cpu-structbert-base3`、`cpu-audio-awq` | `--swift` 指向含固定私有提交的 Git 仓库。音频还需 `--autoawq`。两种数学配置的 CPU 构建和附加依赖不同 |
| `cpu-liger`、`npu-gkd`、`npu-ocr451`、`npu-moe54` | 各自绑定原 Core 历史版本。使用公开 Swift 归档 |
| `npu-ocr446`、`npu-caption451` | 只保留有原始声明的 Native 配置。没有给它们推测候选端 Core |
| `cpu-vllm017-processor`、`cpu-vllm019-processor`、`cpu-vllm029` | 提供 `--vllm-wheel`。前两个空构建仅用于处理器，最后一个使用原 CPU wheel |
| `cpu-bert-gptq7`、`cpu-reward-internlm2-gptq7` | 只保留既有运行时版本检查。需要独立的 Core 来源记录 |

生成私有候选项目时，`--core` 指向包含对应固定提交的 Git 仓库。Native 使用 `--backend native`，省略 Core，生成仅声明依赖的项目。现有的独立现代处理器配置仍遵循 [单测配置清单](../support/unit-profiles.json) 及其独立来源检查。

`check_versions()` 从已安装的项目版本选择配置，并分别核对物理 Torch wheel 和需要的兼容命名空间。私有 wheel 指定其他配置时会报错。该检查只证明版本，不能替代源码、真实设备、数值和同配置双臂验收。切换 Core 或升级依赖应另建有明确来源的配置。

## 发行文件范围

wheel 仅含 SDK 和分发元数据。SDK 源码包可独立重建 wheel，提供配方生成、包检查、显式 AWQ 文档和可独立运行的契约测试。在解压后的根目录执行 `python -m pytest tests`，构建后用 `python tools/check_package.py --artifacts dist` 检查工件。

完整验收工具、冻结上游、训练协议、独立处理器配方、示例及历史回执索引留在对应提交的源码仓库。运行这些工作流请使用完整检出和已有授权的外部证据目录。请勿向发行包添加原始日志或本机安装地址。
