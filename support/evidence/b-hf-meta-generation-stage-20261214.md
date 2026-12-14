# Meta 工厂修复后的完整生成控制与 HF3 首 decode 数值边界

固定 MS-Swift `ff512877`，候选私有源码 tree `a9a198b57c6fcdbe209cab7eb09eb49950c89a52`；不是默认安装认证。原请求、图像、BF16 参数、128 tokens 上限、默认 attention 路由和原 SDK/HF 相等断言保持。

HF3.5 `test_internvl3_5_hf`：**262960.0，一张 RTX 4090，qh04，COMPLETED/0**。原 SDK/HF 完整生成均匹配复用 Native253447.0 的全文，SDK 共87 tokens（含EOS），753个实际 BF16 参数逐位 checkpoint 正确，fallback0，峰值2,744,140,800 B。两条原 FP32 RoPE[64]各只与实际 Native GPU 相差1词、1ULP，最大绝对误差2.9103830456733704e-11，未人工对齐。新真实 core、当前 FA2 ABI/布局及单个公开 CUDA meta 回归通过。这里只通过 pure-control；HF3.5 完整逐步数值仍缺。

HF3 `test_internvl3_hf`：**263001.0，一张 RTX 4090，qh04，COMPLETED/0**；Step123秒，归档退出码0。候选与 Native 各自先完成 return-only 再 root-capture，两者实际 raw returned IDs、SDK template 映射 IDs及全文分别保持 exact。Native 保持旧248972.0全文及90个映射IDs。733个实际 BF16 参数逐位 checkpoint 正确；两条原 FP32 CUDA RoPE[32]逐位 Native 相同。SDK/HF 各有候选89次、Native90次 root forward；两框架各峰值2,420,018,176 B。

**HF3 完整 L2 失败，不能因采集作业成功而计通过。** 两分支首个 prefill logits 通过原 `.01/.01`；call[1]（第一个 decode）的直接输入仍一致，但151674个 logits 中58311个超差，最大绝对误差0.314453125。KV 内部尚未数值对比。call[44]起实际输入token轨迹分叉，其后不作对齐数值通过；候选文本 `prominent` 与 Native `clearly visible` 的差异保留。后续只定位首次 decode 的层／注意力／缓存边界，不裁输入、放宽阈值或强制 Native tokens。

采集回调只保留原引用与元信息，完整 helper 结束后才物化。候选 holder/epoch 变更门禁与 Native inference version 的 UNTRACKED 标记均保留；不声明完整 storage alias 或外部 pointer 写入安全。历史262900、262909、262981失败保留。原日志、数组、权重、缓存留仓外，哈希和实际Step见[结构化证据](b-hf-meta-generation-stage-20261214.json)。

这次仅登记已验证阶段和首差，不增加官方 L1/L2/L3/L4 或完整 node 计数，不修改默认 core pins、源码库存或安装支持。耗时仅用于调度，不授L4。
