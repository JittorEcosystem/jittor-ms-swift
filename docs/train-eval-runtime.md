# CUDA-21: Train + EvalScope

新仓95a5953、core/compat507742d：公开SftArguments/sft_main完成Qwen2-0.5B LoRA五步训练，EvalScope1.14.1对GSM8K main/test完成10条零样本生成评估。

仅限固定版本、五步训练及10条评估功能链路；20%不是模型质量结论。官方test_train_eval_loop未执行，不宣称该pytest、全库、其他模型、精度、数据集、性能或完整数值对齐通过；旧pin失败保留。

Job153749: COMPLETED0:0. Core regression153699:2 passed,14 deselected. Exact revisions, configuration and external artifact hashes: [accepted configurations](../support/accepted-configurations.json). Raw artifacts remain outside this repository.
