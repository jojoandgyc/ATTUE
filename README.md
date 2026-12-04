# Autonomous Target Tracking in Unknown Environments

开发板已提供独立的[低速实车测试入口和日志说明](FIELD_TEST.md)。在原 App 之外运行，使用当前 Gemini 335。

排查走停、反向搜转、地图残留或串口退出时，可参照[开发修复经验与回放方法](DEBUGGING.md)定位第一处异常，并选择对应的验收用例。

ATTUE 是为现有 Gemini 335、RK3588 和双轮差速小车建立的独立工程。首版从实车存档读取带时间戳的传感器数据、已绑定目标的检测结果及轮速反馈。板端项目目录为 `/home/topeet/Desktop/ATTUE`。

### 从仓库恢复

仓库保存 ATTUE 源码、测试、车模、架构图及板端原生栅格和碰撞检测库。实车录像、深度、人物点云及回放输出保存在采集设备上。离线复现具体 CAP 时需要对应的原始录制。

实车入口另外依赖板上的 FollowingCar 相机、电机和模型运行环境。此次基线使用的运行环境为 `/home/topeet/Desktop/rk_car_runtime_module_before_v5_20261124_140149`，基于 `f4e201c1435bebb2d61f36c8218b9bdfb53e3a5f`，含设备本地改动和 Gemini 安装标定。新检出目录使用 `ATTUE_LEGACY_ROOT` 指向已配置的兼容运行环境，运行 `./run-attue --check` 检查配置。原板通过本地 `.legacy-runtime` 链接选择该环境。

V1.0 的电机补丁用于升级已配置的 V0.1 FollowingCar 板端环境，前提是已有该版的双轮限时写入和停车恢复模块。上面的提交号标识上游基础版本。从 ATTUE 项目根目录运行以下命令可补齐 RTU 分段读取诊断、完整迟到回包与短状态帧恢复，以及调用端对恢复的启用。已安装的步骤会自动跳过。

```sh
(
set -eu
export ATTUE_LEGACY_ROOT="${ATTUE_LEGACY_ROOT:-$PWD/.legacy-runtime}"
rtu_patch() { git -C "$ATTUE_LEGACY_ROOT" apply "$@"; }
installed() { rtu_patch --reverse --check "$PWD/scripts/$1" 2>/dev/null; }
install_missing() {
    if ! installed "$1"; then
        rtu_patch "$PWD/scripts/$1"
    fi
}
install_missing rtu-status-timing.patch
if ! installed rtu-status-fragment.patch; then
    install_missing rtu-complete-late-status.patch
    install_missing rtu-status-fragment.patch
fi
install_missing rtu-status-owner.patch
./run-attue --check
)
```

### 当前板端入口

`./run-attue --check` 检查配置。输出中的 `navigation_mode=unified` 和 `global_route_only=true` 表示选中了统一地图路线。现场测试命令为 `./run-attue --drive --duration 60`，由手势启停，运控以 20 Hz 为目标周期运行。默认速度上限为 24 RPM。统一模式支持 `--forward-cruise-rpm 35`、`45`、`65` 三档试验。提速依据人物测距、实际障碍和可用制动余程。未知栅格允许通行，地图仍显示其观测状态。短段、倒车和搜索沿用普通轮速控制。可对照 `attue_write` 的双轮回执和 `attue_feedback` 的编码器实测判断实际速度。

正常运行结束后，三维网页和配套 PLY 展示距车体地平面 **1.40 米及以下**的环境点。记录器在体素融合前按相机安装标定换算高度。粉色人物点单独从原始深度采样，可显示高于这条线的头部和手。每轮实际使用的环境限高记录在 `pointcloud/status.json` 的 `max_environment_height_m`。

地图用采集时刻的车姿投影目标点，以相机前的设定跟距确定站位。全局规划器统一发布跟随、绕行与失见搜索路线。局部直线或圆弧仅作求解候选。完整深度栅格就绪后可以先复核当前路线余段，同时在后台融合历史地图。运控按轮速反馈、剩余距离或转角提前请求续算，在原路线仍可执行时沿线运行，从可达位置接入新路线。

短时失见或试接回尚无可信距离时，地图可以沿最后实测方位给出转向目的。新的实测人物点到达后再更新跟随站位。在完整地图仍在融合时，全局规划器可用新近场深度、有效历史障碍、实测车姿与轮速校验新路线首段。该路线在日志中的原因为 `global_first_leg`，与完整路线走相同的版本交接和轮速出口。人物测距积压时先交付最新观测，`attue_metric_ready` 记录深度进入本进程、几何计算起止和前端交付时刻。

诊断首段交接时，`near_check_timing` 中的 `candidate_ready` 表示几何候选就绪。正式发布见 `first_leg_published`，其中 `source_cap` 是近场深度帧，`cap` 是目标帧。用 `route_revision` 对应 `attue_route_tracking.revision` 和 `attue_write.execution_id` 可追到控制请求及双轮回执。

双轮实测和已确认指令均为零时，发布线程校验首段从原始起点起的完整扫掠区。复核期间车姿有小幅修正，可用最新车姿检查能否接入同一段。若连续四次复核仍未能提交，`first_leg_review_exhausted` 记录最后一次复核期间哪些输入发生变化，便于区分地图、近障和轮速交接造成的等待。

在有有效深度返回的帧中，前进、倒车和原地转向都允许扫过未知格和近地盲区。地图保留原始观测标记，因此新图中的未知格不能抹掉此前实测且仍有效的障碍。若旧路线已到期且双轮已经停稳，新深度可以直接交给全局规划器复核剩余路段。恢复事件 `global_remainder_review` 记录采用的深度帧和结果。

检查 `attue_world_target`、`attue_global_route`、`attue_route_tracking` 和 `attue_write` 可分别看到目标、已提交路线、控制请求与双轮回执。编码器实测记录在 `attue_feedback`。启动检查中的 `local_curve_role=global_solver_hint` 标识此版路线交接逻辑。

`--navigation legacy` 选择上一版控制链做对照。显式 `--body-follow`、`--no-body-follow` 或 `--follow-shadow` 也会选择旧链。默认统一地图已包含搜索，旧版探索试验记录见下文。

[调研、系统结构及 M0–M5 开发计划](PLAN.md) · [首轮实录与仿真报告](FIELD_REPORT.md) · [板端 OpenVINS 构建和人物特征对照](experimental/openvins/README.md) · [用真实 VIO 对齐车、地图与人物](results/run1401/vio/vio-map.png)

板端运控契约：[按证据决策、独立执行、统一坐标与 TF Tree](MOTION_CONTROL_ARCHITECTURE.md) · [运控改动与维护交接](MOTION_CONTROL_HANDOVER.md)。

此前的[现场地图纠错、影子导航与 SLAM 实测](NAVIGATION_SLAM_REPORT.md)包含 CAP1851 同帧车载画面、已修正的地图、影子规划拒绝直行的具体位置，以及板端定位和后台关键帧图的计时。原[历史地图与控制节奏实测](HISTORY_MAP_REPORT.md)已在开头标注更正。

## 用一条命令重放实录

板端示例使用已有 Python 3.10、NumPy、OpenCV。现场对照图另需 Matplotlib。Windows 使用同一套 Python 代码，回放时需能读取完整原始录制及相应标定。输出目录选择新的名字，原始录制与输出分别存放。

```bash
cd ~/Desktop/ATTUE
RUN=data/run_20261122_140146_46230_6600f109
python3 -B -m attue "$RUN" --output results/my_replay --identity 1 1 1 \
  --front 1.12 --rear 0.15 --follow-distance 1.4 --preview-caps 88 1701 1851
python3 -B -m attue.field_view results/my_replay --cap 1851 --output results/my_replay/cap1851.png
python3 -B -m attue.route_probe results/my_replay --cap 1851 --output results/my_replay/shadow
```

`--identity` 按顺序指定本次录制中操作者选定的会话、绑定、跟踪编号。三者仅在这趟录像中均为 1。车体尺寸单位为米。前后长度从驱动轴中点量起，车宽 0.62 来自后轮外缘实测。上例前伸 1.12 来自安装文件中的镜头位置 1.00 加用户实测内凹 0.12，后伸 0.15 是评估假设。跟距 1.4 指轴中点至人物观测点的平面距离。若要求从车头量距，需要换算这段前伸量。镜头可视范围、稀疏纹理和车轮打滑会分别影响地图、位姿和轮速里程计。

## 回放的产物

| 文件 | 用途 |
|---|---|
| `archive.json` | 同时列出原录制器的严格统计、按设备时钟重新配对的连续段，以及灰度/深度覆盖。 |
| `visual_odometry.json`、`angular_check.json` | 按 CAP 给出相邻帧背景特征的公制运动估计，以及相机坐标中视觉转角与陀螺积分的独立比较。 |
| `perception/frames.csv`、`snapshots.npz` | 每个 CAP 的身份、人体躯干表面点、轮速和时间出处。快照按 `grid[帧,y左,x前]` 存储，-1 未知、0 有空闲证据、1 已占据。保存了人的占据证据。 |
| `target/target.csv` | 选定身份在各连续里程计段的测量、预测、速度和过期原因。预测上限为离线试验值 0.35 秒。不同坐标段的数值需要单独解释。 |
| `local/views.csv`、`local/routes.json` | 当前视野与按实测轮速配准后的 1 秒局部地图、路线状态、车体内与边界上的未知格、已测障碍和地图边缘标记。路线坐标从当时驱动轴起算。 |
| `summary.json` | 一次整套回放的输入、定位样本数、跟踪状态与路线统计。 |

## 可单独运行的验证

```bash
python3 -B -m unittest discover -s tests -v
python3 -B -m attue.simulation --output results/simulation
python3 -B -m attue.follow_demo --output results/follow_demo.json
python3 -B -m attue.euroc "$RUN" /tmp/attue-euroc-61-91 --first-cap 61 --last-cap 91
python3 -B -m attue.vio_map_view results/run1401 \
  --trajectory experimental/openvins/results/cap1008-1923.csv \
  --dataset experimental/openvins/results/middle --caps 1176 1428 1851 --output results/run1401/vio
```

EuRoC 导出生成整流单目图、纳秒 IMU 表、内外参和单位。用同一设备时间轴，覆盖不足或跨图像间断的区间会报告原因。软件仿真、录像离线估计和未来现场运动实验分别记录。现阶段板端 App 仍使用原跟随入口，新项目的 Python 回放入口只读文件。

板端已在 `data/` 保存这趟回放需要的 295 个输入文件，共 423,960,651 字节，并在 `ATTUE_INPUTS.json` 中逐文件比对了 SHA-256。Windows 桌面副本包含代码、计划和小型结果；原始图像、深度和 IMU 的基准副本在板端。对于载有原日志路径的成品图，原日志轮换后可在 `attue.field_view` 命令中用 `--run "$RUN"` 指向基准副本。

Windows 单元测试可在项目目录新建 Python 虚拟环境，从 `requirements.txt` 安装 NumPy、OpenCV 4.x 与 Matplotlib，再运行 `python -B -m unittest discover -s tests -v`。板端无 ROS OpenVINS 的 C++ 构建与真实数据回放命令见实验说明。


<!-- attue-verified-prefix-20261123 -->
## 旧链主动探索试验入口（2026-11-23）

源码已通过软件验收并静态接入，使用方法和验证边界见 [EXPLORATION_RELEASE.md](EXPLORATION_RELEASE.md)。先运行 `./run-attue --navigation legacy --check --exploration` 检查配置。探索功能需显式添加 `--exploration`，控制20Hz、试验24RPM不变；本次安装没有操作车辆，回放成功不等于实车验证。


<!-- attue-local-odometry-20261123 -->
## 本地里程计运行链（正式接入，2026-11-23）

普通和 `--exploration` 实车入口均已移除后台回环、全局位姿图和全局地图保存。图模块仅供旧记录离线研究。探索改用当前相机代次及里程计 epoch 的本地坐标系，使用原有滚动深度网格、末见目标与局部前沿；定位重建后不沿用旧坐标。此次候选叠加了独立 RGB-D 里程计交付与有界晚到人物遮罩，控制20Hz、试验24RPM、手势和时限保持原值。详细边界见 [LOCAL_ODOMETRY_RELEASE.md](LOCAL_ODOMETRY_RELEASE.md)。正式安装与回退记录见 LOCAL_ODOMETRY_RELEASE.md。
