# InternVL3.5 条件 encoder 阶段与原像素失败边界

固定 MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，关联 `tests/test_align/test_template/test_vision.py::test_internvl3_5_hf` 和 `OpenGVLab/InternVL3_5-1B-HF`。本批只登记组件阶段，不增加任何 L1/L2/L3/L4 或完整节点；旧原例一致性 L1 `259309.5` 继续复用。这不是 InternVL3-1B-hf 节点的新结果。

`262353.1` 实际使用 1 张 RTX 4090，runner exit0；原 24 层配置、`patch_size=[14,14]`、436 个 CUDA BF16 参数及无 buffers 均保留。全部参数实际值与原 checkpoint 核对，完整 FP32 值 SHA256 为 `3f132f38c08d8bc8cc9637b346ec53770b8b530e8aca534b015097715519b492`；checkpoint SHA256 为 `11effd1da2fc0929957d56de4129d1e7d2aed044ea878d40bf83e95b63d38b39`。独立 Native `259411.1` 直接复用，没有重跑 Native。

| 分支及限定入口 | 独立复核结果 | 可据此认定的范围 |
|---|---|---|
| 封存 Native embedding → 原 24 层 encoder → 原 `model.layernorm` 后处理 | 两次 `[5,1025,1024]`、各 5,248,000 个元素均与 Native 原视觉输出逐字节相同，包含 signed zero；max_abs0、原 `.01/.01` 超差0。 | 仅此固定 embedding 输入后的条件组件结果；该分支绕过候选 patch Conv／embedding。 |
| 原 pixels → 完整视觉塔 | 两次均有 4,896,714 个值不同，2,562,698 个元素超出原 `atol=.01, rtol=.01`，max_abs57.375；两次输出彼此逐字节相同。 | 原像素到视觉塔数值对照仍失败；重复稳定不等于 Native 一致。 |

条件分支输出 SHA256 与封存 gold 同为 `90893e57850d92670577e3350396dd7a8a1b5c54450b1d1893a3cafd8a7b716f`。这里比较的是 BF16 执行结果展开后的连续 FP32 数组字节，非仅最大误差0的推断。原像素分支两次 SHA256 均为 `913b9899e2297930354397d61639c6f45d25c1d70124d6c5769f8aa8c8d66159`。

实际四次视觉遍历合计 96 次 FA2 命中、miss/cast 均为空，单一当前 core 映射、fallback0。采用匹配的 `sdpa` 入口；默认原路由未独立认证。CUDA13 FA2 ELF 来自 `15a4e2fb8ce58c7429d75b57513870b40e50aa15`，经真实 ABI／核心身份核验后复用于当前私有 tree `dc1870a50a69fe6df7e55cf8f96c2f7135e41aeb`、核心 SHA256 `746f2f652326253c162ed010d5f4ca70d84a54a403cc80c95eeb6ad74c7fbdd5`，不声称为 DC 新重建。实际组件证据仅覆盖 BF16 head64 非因果 forward，其他规格、梯度及全部内核 strict 策略未据此认证。

没有执行 projector、语言塔或生成，也没有授予整模型 L2。原像素整塔失败仍保留，不能由条件正结果外推整体通过。私有核心尚无可安装 commit，默认安装未认证。15 个归档条目共 67,489,860 字节由执行方完成两次逐文件 SHA256 读取；本地独立核对 11 份小原件，大 NPZ／缓存留在仓外。见[结构化证据](b-hf-encoder24-conditional-stage-20261213.json)。
