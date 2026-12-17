# D 组 Qwen2-VL 原 NF4 导出与序列化修复

[中文](d-vlm-nf4-original-cuda-20261209.md) · [English](d-vlm-nf4-original-cuda-20261209.en.md)

固定 [MS-Swift ff512877 原函数](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py) `tests/export/test_quant.py::test_vlm_bnb_quant` 在候选 `251853.1` 完成1 passed并产出完整可解析的量化状态；Job/计算Step均COMPLETED 0:0。原生 `243388.0` 直接复用。原Qwen2-VL-7B-Instruct、4bit NF4/double-quant设置、权重精度、5GB分片设置和原断言均未改；原源码中的推理调用保持注释，只验收导出。

qh04/s1实配1张RTX4090、8CPU96GiB，物理GPU3、逻辑cuda:0。730个参数全部在CUDA，其中534个BF16密集参数、196个uint8量化参数；196次量化均走bitsandbytes CUDA backend，实际加载`libbitsandbytes_cuda130.so`（SHA-256 `00901675cb2acb8b1d6015cfe2c2571050bf59c7ce1972e6b6717ffc99b2a285`），fallback0。精确模型版本`ddf2be4f398218a8bd809b0d73c4bbe193c48f9e`，五分片16,582,831,200字节已重新全量验签，并在作业前核对文件身份未变。

首个候选原函数曾完成量化和pytest，但`251771.5`的文件只有730个权重，缺196组、共980项量化状态，未计通过。根因是原生Module.state_dict扁平收集状态，绕过bitsandbytes子类的`_save_to_state_dict`。经用户确认，在原生Module复用既有遍历和角色筛选补齐扩展入口，并保留前缀、destination、keep_vars、非持久buffer与既有post-hook行为。另补齐实际导入触发的通用operator schema/device/overload注册、版本比较协议和XPU构建能力元数据；版本文本保持原值，XPU能力明确为false。代码见[完整私有核心补丁](d-nf4-native-save-protocol-20261209.patch)，适用于核心基线`38696f73a830918593b75053b4a59aa160a46508`，补丁SHA-256 `8ec61a7b6a3931746648c4fa8c7e0144327f4f22d4cc0db4a061d4c50bed7923`；没有声称核心默认main已合入。

16个定向及既有回归最终全部执行通过、无skip、fallback0，覆盖子类额外状态、前缀/destination、keep_vars、非持久buffer、共享模块、既有CUDA hooks及dtype/int64精度。第一次运行的4个可用性误判skip保留且未计通过；旧测试现通过明确的Jittor shim标记识别已安装前端，全部原断言执行。实际导入启动还复用已验证的纯Python FX pytree元数据桥，并标明该shim中不可用且本次导出未使用的torchao/FlashAttention可选后端；Transformers4.51.1、bitsandbytes0.50.2及这些私有条件不能外推默认依赖栈。

修复产物共6,914,855,737字节、2个safetensors分片，含1,710个条目、全部730个原参数和196组NF4状态。全量451,584个F32 scale/codebook元素均有限；量化状态的shape、blocksize64、nested blocksize256和packed-weight字节数均一致，每个量化权重抽读至多4096字节且非退化。独立原生PyTorch2.6的未改QuantState.from_dict又成功解析196组持久元数据；这项CPU辅助读回不运行GEMM或模型推理。所有产物文件均计算SHA，见[机器可读验收](d-vlm-nf4-original-cuda-20261209.json)。这验证导出格式和可解析状态，不授予推理质量或独立数值L2；原函数没有对应断言，不新增矩阵。L3无训练/恢复、L4无原例/用户性能阈值或性能声明，均不适用。

正式计算Step3分04秒，pytest阶段2分27秒；Job13分01秒含冷编译和回归修正。500ms进程树采样峰12,104MiB可能遗漏瞬态，仅作排程依据。完整私有验收回执SHA-256 `7a6faa2477ccfe1eb2ce6312923deda2a42488f6aff73db02adb479f65a0a3e4`，元数据消费者读回回执SHA-256 `cbf8c422ca5fbb50256eab6a8d367ac56a40c0a6ae695d3ff3f648aa7cc836c8`。此前导入失败、缺状态产物和中间Step失败均保留。

本批新增1个CUDA L1和1项完整原体记录。接续[SGLang两项](d-sglang-pair-original-cuda-20261209.md)后，当前D组18个GPU标识中12项已覆盖、6项未完成；另5个CPU-only不补测，官方跳过0。Reward的8,192块质量仍不覆盖默认32,768块；整组尚未完成。
