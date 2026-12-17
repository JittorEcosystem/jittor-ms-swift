# 安装与运行

[English](quickstart.en.md) · [README](../README.md)

此仓库提供固定版本配套与验证工具；**当前不需要 Swift 私有补丁**。保留官方 `swift sft`、`swift rlhf`、`SwiftSft` 和 tuner API。使用 Python 3.11、Jittor 所需 C++ 工具链，GPU SDK 单独按平台准备。

```bash
export STATE="${STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/jittor-ms-swift}"
python3.11 -m venv "$STATE/jittor-env"
source "$STATE/jittor-env/bin/activate"
python -m pip install '.[test]'
python -m pip check
jittor-torch-shim
jittor-torch-shim --check
python -c 'from jittor_ms_swift import check_versions; print(check_versions())'
```

候选环境先安装依赖，最后部署 frontend。安装从固定官方提交构建 Swift，不用同版本号代替源码身份。PyTorch 对照另建独立环境，只安装同一 Swift 源码与配套依赖，不部署 shim：

```bash
python3.11 -m venv "$STATE/oracle-env"
"$STATE/oracle-env/bin/python" -m pip install 'torch==2.11.0' 'numpy==1.26.4' 'pyarrow==19.0.1' 'datasets==3.6.0' 'transformers==4.56.2' 'peft==0.17.1' 'accelerate==1.10.1' 'trl==0.26.2' pytest==7.4.4 'ms-swift @ https://codeload.github.com/modelscope/ms-swift/tar.gz/ff5128777dd3dc5538f1a95fbcc29442c327d7d2'
"$STATE/oracle-env/bin/python" -m pip check
```

该 Torch 安装示例用于 CPU；GPU 环境须单独选适配平台的原生 Torch 构建并核对版本依赖。仓库依赖固定 **TRL 0.26.2**；不要将面向其他 TRL 版本的 `jittor-trl` 环境直接混入本配方。工具拒绝版本或实际 Swift 文件不匹配。

先查[支持范围](support.md)，再用[官方教程](upstream-guide.md)。如需无需下载的实际训练尝试，按[测速指南](benchmarks.md)由独立 Torch 环境生成本地 tiny 输入。CPU 默认；CUDA 显式 `--device cuda`，GPU 由调度器或 `CUDA_VISIBLE_DEVICES` 选择。原始报告、训练输出和缓存留在外部 `$STATE`，不要求额外设置 `JITTOR_HOME`。

[本次固定框架安装集成验证](framework-pin-rollout-20261216.md)。仅登记无 GPU 安装与导入范围。
