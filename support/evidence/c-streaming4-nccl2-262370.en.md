# Four official streaming originals: real two-rank/two-GPU acceptance

Reuse Native261025.1; candidate262370.1 completed0:0 on qh04 with2GPUs. Each runtime covers4unique originals,2ranks each4pass/40original barriers; candidate CUDAint32[1] markers actually sum to[1],zero fallback. Original assertions/source remain unchanged; corebb35 has no new computation change.

Candidate TorchShim2.0.2/CUDA12.2/NCCL2.18.3;NativeTorch2.11.0+cu130/NCCL2.28.9. Distinct physical GPUs were cross-checked from CUDA ordinal through PCI and NVML; each rank sees logicalcuda:0,without manual CVD override. NCCL_P2P_DISABLE=1,NCCL_IB_DISABLE=1,NCCL_SHM_DISABLE=1 bound this to Socket; no default-SHM support claim.

Entry constraints: JT_MPI=0 avoids treating Slurm two-task execution as MPI;--gres-flags=allow-task-sharing retains Slurm device binding. A private cwd/JITTOR_TORCH_PROJECT_ROOT is set before imports,preventing home-wide scan contamination from external jittor_vllm.egg-info. Original find_spec(vllm) isNone after Torch import,without finder/metadata overrides. Both ranks pass exact-cache-SHA/NO_BUILD gates;262133.7/.11 are preparation,not official nodes.

Levels/counts: add4L1 only. Model-numericalL2,trainingL3 and performanceL4 are source-inapplicable; elapsed time/VRAM/barrier count are no performance acceptance. Move4existing IDs fromhosttoCUDA without addingunique coverage;retainCPU63history and failures. Public reproduction command isnull and the wrapper remains unpublished;rawlogs/caches stay outside the repository.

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

## Retained previous failures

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
