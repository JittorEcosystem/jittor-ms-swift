# PEFT完整状态CUDA对照与模型查找

PEFT LoRA在CUDA，未修改原例全部通过。274次原始基础模型及适配器状态比较保留548组独立、实际精度操作数，数值字节哈希全部相同；原deepcopy和序列化前重放原生实际初始化，候选fallback为0。根因position_ids类型错误在Torch arange类型推断入口修复，保留原模型、精度、算法和断言。

find_sub_module原例在CUDA通过：201个参数、2个buffer及12个query Linear模块均驻留CUDA。仅调整模型加载设备入口。这是GPU驻留与查找协议验收；数值、梯度、训练和性能均不适用，不新增L2。

实际源码851c9577同时完成231项CUDA core和CPU工厂定向回归；完整运行库smoke仍未完成，默认运行库固定版本未更改。完整101个正式标识重新审查为33项适用GPU、63项主机逻辑、5项官方跳过。本批新增2个验收节点，C组为GPU26、CPU64、唯一验收90/101，仍缺7项GPU数值验收。既有通过复用，完整GPU目标保持未完成。

[Evidence / 证据](c-peft-state-find-cuda-20261209.json) · [Lookup fixture](../../tools/unit_peft_state_find_cuda/lookup/run_gpu_fixture.py) · [PEFT comparison](../../tools/unit_peft_state_find_cuda/peft/compare.py)
