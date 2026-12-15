# CUB CCCL3 组件修复及发布边界

核心 [PR #12](https://github.com/King-Wood-Shen/jittor/pull/12) 已合并到 `cuda`，提交 `acec05fbd63fe5e6d2a723741aae4e925aed6ae5`，tree `fad68450cfc2b620c7978882d1ec2c387ee9fea5`；三个文件回读一致。CUDA13/CCCL3 删除旧 CUB iterator，原 Mini4B 图片 `bool[1,1320]` 索引编译失败；改用受支持的 Thrust iterator，保留稳定 DeviceSelect、非零判定、顺序、计数和整数精度。

Step `265477.0`，qh04，1 张 RTX 4090：原 CUB 类 8 passed / 0 skipped，包括六项继承用例（含文档契约）和两项新增回归；覆盖原形状、空/全/矩形 mask、int32/int64、NaN/Inf/±0。runtime tree `353a636f77ef02ac0bd8a10b1261848c8950937e`、core `3ab3496489fdc2a90bcb19ea1cdc8ca495d8cf4413ff12f09cd187a7a494a23e`。

最终正常 CPU core：Native 98 passed / 44 skipped / 1 xfailed，Torch 230 passed / 1 accelerator skip，全部 374 collected 计账，exit 0。布局/结构 1,588 passed / 6 skipped。跳过不计计算通过。离线 CUDA13/C++17、CUDA12.2/C++14 和 C++17 编译通过；不声称 CUDA12 实际执行。正常 wheel/sdist、内容审计和默认 baseline 比较通过；1,178 个成员路径不变，仅 kernel/RECORD 内容更新。最终 tree 相对 GPU tree 仅改变已审查的包基线。

同 Step 后续私有 eager 整模型诊断越过编译失败，两次完整生成、观察器/共同前缀控制、541 个原 GPU 参数核验通过，但 **12/12 原 `.01/.01` logits 向量仍失败**：116,056 / 384,240 元素超差，max abs 0.25。保留作业 FAILED `2:0`、归档成功。参考复用 Native `254242.1` 的 post-forward last-position logits，不声称已采集新的 Native consumer 边界；私有 eager 控制不认证官方默认路由。

[结构化证据](b-cub-cccl3-component-release-20261215.json) 保存门禁、设备与摘要。只验收 CUB 兼容性及发布门禁，不增加官方等级、完整 node、默认安装、stock baseline 或 L4。B131 和 `test_internvl2_phi3` 整模型数值缺项保持未完成。
