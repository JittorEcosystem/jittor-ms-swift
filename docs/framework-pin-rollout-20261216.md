# 固定框架安装集成验证（2026-12-16）

[English](framework-pin-rollout-20261216.en.md)

本次将默认 Jittor 与 jittor-compat 的固定提交从 `4b92e2e735942dc234b80c2c058a1092a4bfe7fb` 更新至已发布的 `ece4bfbc079a8f5e2b2c6b0b827ae1625b115234`。两包版本仍为 2.0.2，Swift 仍固定 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`。实际 recipe 版本未变：Transformers 4.56.2、PEFT 0.17.1、Accelerate 1.10.1、TRL 0.26.2、msgspec 0.19.0、NumPy 1.26.4、PyArrow 19.0.1、datasets 3.6.0。版本检查函数和当前安装说明同步到这些既有值；独立 CPU 训练协议及历史版本证据不变。

在独立 Linux Python 3.11.15 环境中，先按 RECORD 复制现有非框架依赖，再从上述真实固定 URL 正常构建、安装 core/compat 和 Swift；新集成包正常安装。没有下载新 Torch 或模型。依赖沿用是显式的安装前提，本次不宣称在空环境完成全新依赖解析。旧环境中遗留 jittor-torch 2.0.1 的版本冲突保留为失败记录；旧框架共享目录与该分发均未复制到新环境，原环境未改。

实际通过：安装前后及部署后的 pip check、全部九项 recipe 版本、正常 shim 部署与检查、已安装 Swift 全部固定源文件、SwiftSft（`swift.pipelines`）/TransformersEngine/推理请求 API/Transformers/PEFT/Accelerate 的真实导入，以及 `swift sft --help`、`swift infer --help`。安全官方节点 `tests/general/test_template_meta.py::test_replace_system_preserves_non_string_elements` 只收集 1 项，未执行测试主体。正常 g++ CPU 核心构建完成；944 份源码、输出与构建参数的 current 签名一致。已安装的 1362 份发布运行时文件与发布包逐字节一致；CPU 小 Tensor 探针结果为 2、实际 device=cpu、fallback=0；最终封印进程未加载原生 Torch C 扩展。

私有第一版验证入口错误地从 swift 顶层导入 SwiftSft，原失败回执保留；第二版仅纠正其固定源码真实导出路径，并补完尚未通过的导入、CLI 和收集阶段。没有修改 Swift 或框架实现来通过门禁。CPU 核心 SHA-256 为 `58e4a827ee22e8a1ac05c464c0debe7de9cbbb38e03f261a66bf1071fe9b645b`。

本次没有 GPU/Slurm、没有模型推理或训练，不增加官方 L1/L2/L3/L4、完整用例或设备通过数。三 Qwen 已有 L2（261093.5，PR35）按其 TF4.46.3/私有 core 原范围复用，不作为本次默认 recipe 的新 GPU 数值验收。

原始安装回执（包含保留的第一版失败）SHA-256：`cdeb1e43079533719e3dc9043eb697cdd4c810d8c8d9cd97e6cbb060bd2e660a`；补缺 API/CLI/收集回执：`c0e2e7983bf4f19712be09a89d83637490a8d027b1f088b1d4b389069b5a138a`；最终源码、依赖及构建封印：`e7ba03ca9f8cf0ad17aac1bc80d1ef364fea8dbda70c2f573194c61524386956`。原件位于本组服务器证据目录 `support-unit-sol-b/evidence/framework-pin-rollout-install-v1-20261216`，小件封存包 SHA-256 为 `2838d7f6ba062b71f143795ea0a317dcaf26d94659d30049670db2ae3ebefaf8`。
