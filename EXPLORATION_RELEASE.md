# ATTUE 主动探索软件接入记录

当前已升级为本地里程计正式入口；本次安装、轨迹记录与回退说明见 [LOCAL_ODOMETRY_RELEASE.md](LOCAL_ODOMETRY_RELEASE.md)。下文保留此前主动探索接入记录。

2026-11-23 总监通过软件验收后，motion_dev 在无运行会话下静态安装。

- 正式路径：`/home/topeet/Desktop/ATTUE`
- 可回退备份：`/home/topeet/.local/state/attue-before-verified-prefix-8cu390d2`；原文件位于 `files/`，完整清单见 `INSTALL_MANIFEST.json`。
- 冻结候选和详细报告：`/home/topeet/.local/state/attue-verified-prefix-candidate-qzxa1ti8/CANDIDATE_REPORT.md`。
- 软件回归469项、独立撤销/双写15项通过。实际5cm增量atlas的合成几何闭环37段完成绕墙、末见位置和新图前沿观察。
- 仅做软件安装和静态检查，未进行实车验证、未打开设备；不改共享协议、控制20Hz和试验24RPM限制。

先检查配置：

```bash
cd /home/topeet/Desktop/ATTUE
./run-attue --check --exploration
```

确认你已检查车前1.4米起步区域后，可自行手动运行90秒试验：

```bash
cd /home/topeet/Desktop/ATTUE
./run-attue --drive --exploration --start-clear-m 1.4 --duration 90
```

`--start-clear-m` 表示操作者已检查的区域，按现场实际情况设置。`--exploration` 需要显式添加；不加仍用原入口行为。程序继续使用点赞开始/恢复、张掌暂停。部分路线只代表已检查的前缀，原目标锚点和阶段不被中途点替换。
