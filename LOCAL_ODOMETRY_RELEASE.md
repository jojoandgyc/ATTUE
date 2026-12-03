# ATTUE 本地里程计候选

状态：2026-11-23 已经总监限定软件验收并静态接入正式目录；尚未进行本版实车验证。

验收消息：9dc6ed07-65e4-4c8c-abd4-179dadf2cff0。
冻结候选：/home/topeet/.local/state/attue-local-odom-candidate-tiw_khx7。
回退备份：/home/topeet/.local/state/attue-before-local-odom-rrlu8_l3；清单与逐文件原值见 INSTALL_MANIFEST.json 和 files/。

## 运行内容

普通入口和显式 `--exploration` 均不创建或启动 LiveGraph，不提交图关键帧、不轮询图、不保存全局地图。已有离线图工具仍可读取历史记录。日志和有界本地灰度/深度/栅格诊断仍保存；这些不作为全局重定位依据。现有 attue_map 每条有效原位姿记录运行/session、本地稳定 frame/scope 和真实 RGB/深度曝光。第一段标 session_relative，随后未对齐独立段标 independent_unaligned；不会把坐标重建前后拼成连续全局轨迹。

独立 RGB-D 里程计、当前深度视图、滚动局部地图与唯一轮速发送链保留。人物遮罩晚到窗口仍为原就绪时间100ms，原曝光和映射期限不刷新。每个相机代次与里程计 epoch 声明独立的本地坐标系：恒等变换、同 epoch 稳定 revision 1、空稀疏提示，不虚构图关键帧或跨 epoch 对应关系。

探索继续用实际末见位置、3秒/65度有界扫描、可达局部前沿及原局部规划。扫描和后台局部路线并行，已就绪的有效路线可直接接续；没有新增固定3秒等待。新 epoch 不延续旧目标坐标、旧地图或旧访问记录，需要重新取得真实目标依据。暂停、现测障碍、冻结深度、原时间到期和双轮写入检查仍有效。

## 软件检查

在候选根目录运行：

```bash
./run-attue --check
./run-attue --check --exploration
python3 -B -m unittest discover -s tests -v
```

两种 `--check` 输出应包含 `navigation_frame: local_odometry`、`graph_backend_enabled: false`、`global_map_recording: false`、`hardware_opened: false`。本轮不运行 `--drive`，不打开相机或电机。

## 已知边界

取消全局图减少后台计算与全局落盘，不等于消除弱纹理定位失败、USB断流或控制延迟。短合成CPU对照只证明后台开销被移除，不证明实车延迟稳定改善。里程计坐标重建后无法自动找回旧世界的目标；这是取消全局重定位后的明确能力边界。完整验证、指纹和安装状态以本候选 CANDIDATE_REPORT.md 及 verification/final 为准。

## 安装验证与手动测试

软件495项/0跳过、65项真实生产类离线检查、独立否决及静态配置检查通过。安装只复制源码与本文档，没有复制临时录制、测试结果或地图数据。

操作者检查起步区域之后，可手动运行（本次安装未执行）：

```bash
cd /home/topeet/Desktop/ATTUE
./run-attue --drive --exploration --start-clear-m 1.4 --duration 90
```

起步已检查距离按实际情况填写。点赞开始/恢复、张掌暂停；控制20Hz、试验24RPM不变。不加 --exploration 时仍使用同一本地里程计入口，但不启用局部前沿探索。
