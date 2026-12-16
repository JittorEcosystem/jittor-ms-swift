# Mini4B actual layout7 输入诊断（2026-12-16）

[English](b-mini4b-actual-layout7-diagnostic-20261216.en.md) · [公开字段与哈希](b-mini4b-actual-layout7-diagnostic-20261216.json)

`270550.0` 使用一张 RTX 4090，COMPLETED 0:0，241秒。原 `test_internvl2_phi3` 的四次完整调用执行结束，JUnit 1 passed、0 failed/error/skip。使用 source tree `56ccac15cb9a32099e079fa5abe927c60a7d8982` 和 core `79fed6fe4f97edb47a7a19803abaddfe1270329b887d03d51f637e17eb935cda`；这不是默认安装执行的证明，也不发布该实验快照。既有原例功能L1（PR50等）直接复用，不新增官方节点或等级记录。

在第二次请求、第49个预测、layer0边界，实际布局是 **layout7**，不是旧 synthetic `270133` 的 layout0。物理Q为 `[1,1,32,96]`，K/V为 `[1,1368,32,96]`，保留seq-major步幅、原scale `0x1.a20bd700c2c3ep-4`、mask/bias及原标志。五份原始NPY的文件哈希、raw值哈希、布局和独立no-alias检查均通过；归档SHA独立复核通过。原始数组和缓存留在仓外，公开摘要不包含个人路径、设备地址或原始数据。

**该packet仅合格为诊断输入。** 采集显式force clone并进行一次group sync，这会改变fusion。五个角色在同步前都没有独立raw记录，其同步前数值位均为 **UNKNOWN**。Q/K/mask当时已有驻留存储，这只说明存储已物化，不能倒推数值已捕获；V和bias当时尚未物化、没有驻留存储。同步后原tensor与clone逐字相同，只证明被迫物化后的那个边界；原tensor没有作为第二套独立raw数组留存，不能据此声称未观察/plain路径保真或原kernel消费了相同字节。第二次调用与前置plain控制只共享48个token，后置控制完整相同，仍不授plain保真。

seed42由原函数/helper源码绑定，没有额外保存raw RNG state，不能增加RNG可重现性或排除随机状态根因的结论。不得由这次原例JUnit、no-alias或同步后逐位相同，推导整模型L2、根因证明或根因排除；L3/L4对原推理函数不适用，241秒只作排程信息。

独立审计SHA256：`1a76940c02ecd762c0f049cb8a1eddb54f8a01141aa98992c76bb81297d2377e`；packet SHA256：`795837d5375356bb9532c502b05f814bae0935d6c3b776598254bb51497d9f10`。下一步只使用这些实际layout7字节进行组件重复，再单列Native真实route跟踪和FP64组件参考；本记录不声称这些后续阶段已完成，不重整模型。
