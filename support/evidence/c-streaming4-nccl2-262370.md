# 四条官方streaming原例：真实两rank两GPU验收

Native261025.1复用；candidate262370.1终态COMPLETED0:0，qh04/GPU2。每端4unique、2rank各4pass/40原barrier，candidate真实CUDAint32[1]归约为[1]、零fallback。完整原断言与源码未变，Core仍bb35，无新计算代码。

候选TorchShim2.0.2/CUDA12.2/NCCL2.18.3；NativeTorch2.11.0+cu130/NCCL2.28.9。两独立物理设备由CUDA ordinal→PCI→NVML交叉核验，每rank可见逻辑cuda:0，不手动覆盖CVD。NCCL_P2P_DISABLE=1、NCCL_IB_DISABLE=1、NCCL_SHM_DISABLE=1，仅Socket限定配置；不声称默认SHM全支持。

入口限定：JT_MPI=0防止Slurm双任务被误判MPI；--gres-flags=allow-task-sharing保留Slurm单任务设备绑定。私有cwd与JITTOR_TORCH_PROJECT_ROOT在导入前设置，避免home全目录扫描误纳外部jittor_vllm.egg-info；原find_spec(vllm)在Torch导入后为None，无finder/metadata伪造。两rank精确缓存SHA与NO_BUILD门均过；262133.7/.11只是缓存准备，不计官方节点。

等级与计数：只新增L1四项；L2模型数值、L3训练、L4性能原例不适用，不把耗时/显存或40次协议调用当性能验收。四个既有ID从host迁CUDA，unique不增；全部CPU63历史与旧失败保留。公开复现命令null，wrapper未公开；原始日志/缓存不入仓库。

Archive SHA256 `05cfe54eae7fc27f6d786502c25e51b91df2144a7ea2ee1da09b8da2100559df`;42files verified. [JSON](c-streaming4-nccl2-262370.json).

- `tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_fetch_by_routing`
- `tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_injected_tags_route_correctly`
- `tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_interleave_preserves_per_dataset_tags`
- `tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_routing_matches_non_streaming`

| Runtime | Rank | Actual Step | Pass | Original barriers | Summary SHA256 | JUnit SHA256 |
|---|---:|---|---:|---:|---|---|
| native | 0 | 261025.1 |4|40|`4db62e38d5b38369e2ceae2568d18baff53cbbc624d8b88fdbb6680b7608e872`|`f7d2ff1c18d5bf0f41b8eec118e0c1f1be0a5ab8f488616949841cda15d29a20`|
| native | 1 | 261025.1 |4|40|`508275de448beec6c22484df2db5fd080fc1681178eea20e0baf258a268da215`|`1d1cb00615fd8ec10e9ebaabe4bb355603eeafab6d768926b6b297aba76c8217`|
| candidate | 0 | 262370.1 |4|40|`23eb1cff640f91f02338ec28daaf6d5a82dde2f5963fe044cfd35fbf0f1ab44c`|`9ccfd5824321f86831eb0c8dded67575910131784accb3bd01fe3b8a4f13bfed`|
| candidate | 1 | 262370.1 |4|40|`ff0b9c41462f9b77367a4cae755e394051114e64c4a8b3e47f1ed92c7ae61a89`|`634ff5865115787e86b89813c53d87d87a9d3d77e8c77eed11f7fbcee56feef1`|

## 保留的历史失败

| Job | Original batch exit | Archive SHA256 |
|---|---:|---|
|260946|3|`5172fbfcebd25969b71e1b1392032a962e7c7df114620ca00b5f20bd2e9057b2`|
|260963|3|`68fdce2b504eb595810ca5014f4d1e36364ef0205df3685bd925f15d95c53efd`|
|260968|3|`b34d568e284bb7345413c84dc40cd5357ad0656cf4d51a1ecbb138f068f160ff`|
|260997|134|`95c013edc99e9b5a46bff279aaf1f53bb8270b54b39a4cd0b7fcb46ffdc31f4b`|
|261025|1|`421c04157bdd4290ef1eae285c21be81661e7bda98d51706df4a9af099c40eb5`|
|261089|1|`d92a028db8d42c884f0abae117b403a253fdd73ef87a500d629c9a7b89f00f04`|
|262168|3|`9bb0c91e8ad2f8ed1a93c41289a12abf3c0a64863d6c07ae9206a94f2742e54c`|
|262184|3|`1aed1ed21f4fdac364922c0db2d24b4a95fa03802a766710cfe908fc81c36c50`|
|262219|3|`ca5c2a717da349065997a8eef5673643e89e27104ce7a56895c8282a4003c50b`|
|262266|1|`4ab82227845c918af1eddc6dea6f81dc596fc0cee90dd9d2a4ab85dfb8b4b876`|
