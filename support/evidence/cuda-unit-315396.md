# GLM-4V-9B

`tests/test_align/test_vllm_vlm.py::test_glm4v`

315125.0 (cscg-qh04, 14918 MiB) · 315396.0 (cscg-qh04, 14020 MiB)

两端保持 BF16、4096 词元上限、0.6 显存比例和 16 GiB 权重暂存配置。候选使用 LBHNC、512 个 16 槽的 KV 块，并在首次分配和映射时同步。两端均返回非空回答，输入 1612 个词元，生成 64 个。预处理像素及回答措辞有差异。候选在 pytest 通过后报告强制清理 EngineCore 的警告。未验证默认块数下的非法访存已修复。

原生和候选各用一张 RTX 4090，均完成官方用例，原例只打印回答，没有文本断言。上方显存为各步采样峰值。候选父进程退出时回退计数为零，工作进程仅核验启动状态。未采集逐词元分数，不计入 L2 或固定版验收。

[JSON](cuda-unit-315396.json) · [903f08c](https://github.com/JittorEcosystem/jittor-ms-swift/commit/903f08ca830e66df6522b9a3920bac345c09bbd7)
