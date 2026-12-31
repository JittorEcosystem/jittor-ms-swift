# TeleChat2 修复配置验收

## 固定源码的模板验收

[原生和候选回执](telechat2-native-324246.json) · 324246.0 (cscg-qh04) / 318125.0 (cscg-qh17)。各用一张 RTX 4090。双端原始 pytest 均通过 Swift 与 Jinja 的回复相等断言，候选回退为零。在已登记的加载器修复配置下，双端对同一中文问候的两种模板均使用 21 个输入词元、生成 9 个词元，回复一致。318177.0 与 318178.0 的独立 FP16 分数对照超差，后续有序归约配置同样未通过 L2。 原例只断言文本一致性，无训练、恢复或性能要求。本次只登记模板功能，不新增数值或性能通过记录。

## 历史记录

`tests/test_align/test_template/test_llm.py::test_telechat2` · `TeleAI/TeleChat2-7B-32K` · [758cf0c](https://github.com/JittorEcosystem/jittor-ms-swift/commit/758cf0cf48fe19f177bf03295c9059f5e5772c76)

原生端 254126.0 使用修复过的加载器和调整过导入位置的测试文件。候选端保留 ff512877 测试文件，在运行库注册 TeleChatLoader 并按基类签名传入 model_kwargs。两条模板路径使用原系统消息，生成的回复通过原相等断言。

候选端 279415.0 在 cscg-qh04 使用单张 RTX 4090，核验 13 个模型文件，采样峰值 17408 MiB。JUnit 通过 1 项，后端回退为零。两条路径的 21 个输入 token 和 9 个生成 token 相同。逐层观测读取了张量并触发同步。第二条路径额外记录的一组预填充含非有限值。未加逐层观测的 279370.0 回复不一致，数值稳定性仍未确认。仅记录带观测的修复配置，固定版、独立数值和性能统计均不变。见[设备和文件凭证](e-astra2-telechat2-profile-20261219.json)。
