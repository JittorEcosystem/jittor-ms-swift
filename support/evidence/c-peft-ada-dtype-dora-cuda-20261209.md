# PEFT AdaLoRA、dtype与DoRA CUDA L2

三个未修改官方CUDA原例完成独立L2：AdaLoRA的346次原状态比较、692组操作数逐字节一致；PEFT dtype的274次比较、548组操作数逐字节一致；DoRA转换的432次比较、864组操作数全部通过，候选fallback为0。保留完整原模型、dtype、算法、保存重载转换及原断言。

DoRA在prepare前对齐原生实际的首个随机基础模型及144个LoRA A/B张量；72个派生magnitude由两端独立计算，绝不写入原生派生结果，并在重放前检查原LoRA-B为零。864组操作数中，576组随机状态逐字节一致，288组派生magnitude通过预声明rtol1e-5/atol1e-8，最大绝对差5.960464477539063e-8。原例重复转换、覆盖转换及全部重载分支均保留。

复用既有CUDA L1，新增3项L2；其中2个新增总验收节点、1个CPU转GPU，C组现为GPU30、主机逻辑63，唯一验收93/101，另有5项官方跳过。FP32/BF16 LoRA注入及ViT数值阶段尚未完成。原例没有梯度、优化器轨迹或性能断言；完整GPU目标和运行库smoke及发布仍未完成。

[Evidence / 证据](c-peft-ada-dtype-dora-cuda-20261209.json) · [DoRA fixture](../../tools/unit_dora_cuda_l2/run_gpu_fixture.py) · [DoRA comparison](../../tools/unit_dora_cuda_l2/compare.py) · [PEFT comparison](../../tools/unit_peft_state_find_cuda/peft/compare.py)
