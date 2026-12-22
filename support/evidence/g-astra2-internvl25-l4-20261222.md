# InternVL2_5-4B · CUDA L4

`tests/test_align/test_lmdeploy_vlm.py::test_internvl2_5` · [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff512877/tests/test_align/test_lmdeploy_vlm.py) · [L2](g-astra2-internvl25-4b-20261219.md) · [JSON](g-astra2-internvl25-l4-20261222.json)

原生与候选在 `290138.0` 内依次使用 qh13 的同一张 RTX 4090，作业与 Step 均正常退出。每端复用各自加载的引擎，调用原始 Swift `_infer_image` 七次。候选沿用 L2 的隔离注意力和投影实现，关闭自动图重放。14 条回复均与归档原生 `287279.0` 一致，候选后端回退为零。

每次调用前后均同步 CUDA。每端预热两次后，取五次实测的中位数。PyTorch 为 709.57 毫秒，Jittor 为 689.45 毫秒。候选与原生延迟比为 0.971651，上限为 3。候选两次预热耗时 1.871 秒和 0.695 秒。延迟结论仅覆盖热运行。

每个进程运行期间按 20 毫秒间隔采样设备显存。原生与候选峰值分别为 21,480 和 22,200 MiB，比值为 1.033520，上限为 2。采样可能遗漏短时峰值。本次仅覆盖 Swift 单图请求，文本由 TurboMind 生成。尚未验证 pipeline 性能或默认安装。
