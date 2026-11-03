# 本地 HW 工作台界面

这里保存现有私有工作台的 HTML、CSS 和 JavaScript。沿用 CUDA 工作台的布局，增加“直接复用”范围、筛选与 CSV 字段。复用决策的唯一来源是 `support/ascend-direct-reuse.json`。

更新已有工作台：

```bash
python tools/hw-dashboard/prepare.py /absolute/path/to/existing/hw-adaptation-board
```

该命令只复制三个界面文件和复用决策，保留已有审计数据、证据档案与服务端。刷新原本地页面即可。页面依赖原工作台的 `/data/audit.json`、`/data/delivery.json`、`/api/evidence` 和 `/api/status`；接口不可用时显示错误或未知，不产生设备通过结论。服务器盘点、原始历史、网络配置和实时 SSH 后端不打包进此目录，也不发布到外部网站。

“直接复用”与历史完成状态分开。19 项任务绑定 8 组范围，Ollama 单列导出流程。它们取消相同配置从零实现的工作，不改变正式支持矩阵。旧历史计数及 646 项不可恢复记录的限制仍显示在页面中。
