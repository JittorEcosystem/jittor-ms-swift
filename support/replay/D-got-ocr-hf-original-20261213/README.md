# GOT-OCR HF 原官方 CUDA 用例验收

恢复并验证 `full-private-core-source-snapshot.json` 指定的完整源码，再按 `assets-reverified-r17.json` 准备原模型与 PNG。`run_single_gpu.sbatch` 是记录的原提交入口；原始分配中先运行冻结 LM 诊断，再调用 `run_original_observed.py`、`original_driver.py` 和原 pytest 用例。绝对环境/资产路径为记录值，移植时需要明确替换并重新构建缓存，不可重命名缓存键。

大资产和缓存不包含在公开包中。原例可单独通过 `run_original_observed.py` 回放；冻结 LM 仅是诊断前置，所需 Native 数组与 SHA 在 `frozen-assets.json`。`evidence/candidate-260907/frozen-LM/report-source-clarified.json` 解释旧诊断模板的源码标签，原始数值报告不覆盖。
