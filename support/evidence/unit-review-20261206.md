# 2026 年 12 月 6 日官方单测复核

[English](unit-review-20261206.en.md) · [单测验证记录](../../docs/validation.md#unit-tests)

统计按固定上游 [MS-Swift 4.5.2 · ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 的完整 pytest 用例 ID 去重。此次补登记 4 项选定配置下的 Jittor CUDA L1 原例通过。完整验收仍取决于各用例适用的数值、状态和性能要求。原始日志、集群标识和模型文件由执行方留存。

<a id="nemotron"></a>

## A · Nemotron 与 Guard 数值诊断

- `tests/llm/test_custom.py::TestCustom::test_custom_model`。Nemotron Mini 4B FP16 的未修改原例在独立 PyTorch 与 Jittor 各通过 1 项。Jittor 的 324 个参数张量与一个缓冲区均在 CUDA 上，回退计数为零，原例回复一致。
- 同卡 L4 配对测试在两个模板路径上的 Jittor/PyTorch 同步延迟比为 1.66 和 1.69，峰值显存比约 1.00，满足延迟 3 倍和显存 2 倍的冻结上限。独立 logits 对照仍未通过。
- Qwen3Guard 与 YuFeng 的定点运行只增加定位证据。YuFeng 的对照在注意力输出已观察到差异，L2 暂无通过结论。

## B · 多模态处理器

固定的五项原例在 Jittor 和独立 PyTorch 各通过 5 项。两项图片用例的已保存原始数值一致，设备记录显示 Jittor 的 `pixel_values` 在 CUDA，而 PyTorch 参考捕获的输出在 CPU。同设备 CUDA 对照仍待核实。

| 原例 | 捕获到的 Jittor 输出设备 | 跨框架原始输出 |
|---|---|---|
| `test_qwen2_5_omni_image` | `pixel_values` 在 CUDA，其他输出在 CPU | 一致 |
| `test_qwen2_5_vl_image` | `pixel_values` 在 CUDA，其他输出在 CPU | 一致 |
| `test_qwen2_5_omni_audio` | CPU | 有差异 |
| `test_qwen2_5_omni_video` | CPU | 有差异 |
| `test_qwen2_5_omni_video_use_audio_in_video` | CPU | 有差异 |

上述设备是原例比较前捕获的输出驻留。这批不增加 CUDA L1 选定通过数。

## C · CPU 原例

四个 top-k 拼装用例的 CPU 原例和精确数值对照已通过，L4 不适用，结果已在[主验证页](../../docs/validation.md#unit-tests)登记。三项适配器的 CPU 原断言通过继续复用，跨框架权重或 logits 证据仍待补齐。此次不增加主机或 CUDA 已选节点。

## D · SGLang 与量化导出

- [SGLang engine 和 infer](../../docs/validation-d-sglang-engine-infer-original-20261206.md)通过的是独立原生 PyTorch/SGLang 单侧原例。Jittor CUDA 尚无对应通过证据。流式原例虽有通过的 JUnit，仍未观察到非空流式回复。
- [BERT GPTQ](../../docs/validation-d-export-bert-gptq-original-20261205.md)、[FP8](../../docs/validation-d-export-fp8-native-20261205.md)和[Reward GPTQ](../../docs/validation-d-export-reward-gptq-native-20261205.md)已有 Jittor CUDA 原例通过证据，补入 L1 统计。Reward 的准确率差 bootstrap 下界为 −0.024，低于冻结门槛 −0.02，L2 未通过。各项其余验收范围见链接。
