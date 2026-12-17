# Embedding Native Flash 依赖核证，非官方用例通过

范围仅为 `tests/train/test_embedding.py::test_embedding` 的 Native 运行前置。已核对社区构建 wheel 的完整 242,514,064 字节及发布 SHA256；105 个文件的 RECORD 通过，85 个 Python 源文件与固定的上游 2.8.3 逐字节相同。CUDA 二进制的源码可复现证明未提供，不作该项声明。

ELF 所需 GLIBC 最高为 2.32，当前主机为 2.34；C++ 版本符号也满足。独立真实 Torch 2.11.0+cu130、Transformers 4.56.2 进程成功导入 FlashAttention 2.8.3，实际加载 CUDA13 和该候选扩展；无 Jittor、无 CUDA 初始化。原 pytest 精确节点收集通过。初次 `swift.cli.sft --help` 只覆盖前置 tuner 解析器，已另外实际导入公开 SFT pipeline 并取得完整参数帮助；两者证据边界分别保留。模型13文件及数据重新完整核 SHA，原模型 ID 精确镜像和完整5749行STSB加载核对通过；不使用缩小数据。

已按确认方案提交单4090 Job267216。记录时仍 PENDING/Priority，无实际数字 Step 或分配设备。上卡后先做 UUID 和 BF16 dense/packed 前后向预检，随后在同一分配运行原 batch4、累积4、1745训练/17验证、437微步、110更新与22次保存/评估。checkpoint位于独占节点scratch，逐份读取模型适配器、优化器、调度器及RNG后保留必要证据；不承诺scratch原件永久保存。独立终态验收还须核Slurm、JUnit、所有回执、优化器计数和有限训练日志。

**仅依赖和离线入口预检通过，原GPU测试未执行，L1/L2/L3/L4均不新增。** A组完整43/剩余65不变。wheel及大资产留服务器，Mac只保留小回执，原慢速下载部分文件已保留。

完整原始回执、文件SHA及提交记录见[机器可读证据](a-embedding-native-flash-readiness-20261215.json)。
