# OpenVINS 单目实录回放

本目录把设备时间连续的一段 Gemini 335 灰度图、陀螺和加速度计逐条送入 OpenVINS v2.7 的 `VioManager`。每段独立初始化。统计只接纳已初始化且滤波器状态时间与当前曝光一致的输出。CSV 的位置单位为米，表示 IMU 在估计世界坐标系中的位置，四元数为 JPL 的世界到 IMU 旋转。没有独立轨迹真值。

## 14:01 实录

在同一台 RK3588 的 Ubuntu 22.04.4 ARM64 上完成无 ROS 原生编译和离线运行。输入为 `run_20261122_140146_46230_6600f109`。按设备时间确定的四段总计 998 张图。每段用相同的配置和初始化逻辑，从零开始；位置原点及航向不跨段衔接。

| 独立片段 | 输入图像 / IMU | 已初始化输出 | VIO 路程 | 同期双轮反馈推算路程 | VIO 高度变化 |
|---|---:|---:|---:|---:|---:|
| CAP1–987 | 329 / 3,260 | 246 | 2.56 m | 1.40 m | +0.03 m |
| CAP1008–1923 | 306 / 3,019 | 281 | 8.69 m | 7.02 m | +0.02 m |
| CAP1935–1971 | 13 / 121 | 0 | — | — | — |
| CAP2025–3062 | 350 / 3,471 | 325 | 76.61 m | 8.20 m | +6.84 m |

CSV 和同名 JSON 在 `results/`。路程按相邻输出位置之差的模长求和，统一使用 CSV 复算值。轮速对照采用两个驱动器都完整应答的反馈，同窗按 `abs((left_rpm+right_rpm)/2) × 0.816814/60` 对时间积分，代表驱动轴中心的参考值。未补齐两端不足一个采样周期的时间，车轮可能打滑，IMU 与驱动轴中心也有位置偏移。各段覆盖时间与最大反馈间隔在 JSON 中。

CAP1 和 CAP1008 的前两秒分别有 186 和 197 个被双轮零速反馈前后包围的加计样本，初始化的速度为零。CAP2025 段的前两秒没有这样的样本，引擎日志记录了动态初始化。该段有状态输出，但平移结果严重偏离轮速参考。不能把这条轨迹交给运动规划。静止测得的比力模长中位数在四段为 9.82–9.83 m/s²；相机光学坐标的主分量为负 Y，符合相机 Y 轴向下时静止比力大体向上。OpenVINS 静止初始化按 `R_GtoI × [0,0,+9.81] + b_a` 对应实测比力。现有证据支持归档使用的 m/s² 数量级，未提供独立的轴间外参或倾角真值。

## CAP2025–3062 人物遮罩对照

对同一批整流图和 IMU，保持同一起止时间、参数、静态/动态初始化选项与线程设置。基线向 OpenVINS 提供全零遮罩；对照使用已保存的目标、所有候选及被过滤的人框，映射到同一整流/裁切像素平面，白色区域排除定位特征。350 帧中 346 帧有排除区域，面积中位 18.35%，另 4 帧没有临近人物记录，保留全零遮罩。

| 处理 | 独立运行的逐帧轨迹长度 | 高度变化 | 有效状态 |
|---|---:|---:|---:|
| 全零遮罩，两次 | 76.614 / 76.616 m | +6.84 / +6.84 m | 325 / 325 |
| 排除人物，两次 | 10.696 / 10.696 m | −0.046 / −0.046 m | 325 / 325 |
| 只用曝光前已发布的人框，一次 | 11.013 m | −0.041 m | 325 |

五次的有效状态均覆盖 CAP2100–3062，同窗轮速路程 8.20 m。使用曝光前后 0.20 s 人框的离线遮罩将剩余路程差缩至约 2.49 m。严格因果对照进一步要求检测源帧距曝光最多 200 ms，且原日志中目标检测的实际发布时间已早于或等于当前曝光。350 帧中仅 16 帧有此类遮罩，其余延用全零；最近检测对应的源图像年龄中位为 167 ms。此时路程差约 2.81 m。这提供了及时屏蔽移动人物特征的工程依据，尚未测得实时映射延迟、外部真值或其他行程的精度。

## 在板端临时目录复现

以下命令使用已有的系统 Eigen/Boost 和 Python OpenCV。私有依赖下载通过本机 APT 元数据的 SHA-256 校验，`dpkg-deb -x` 解包至临时目录。源码固定在 `93adc241390d13e99232652cf05cbe18a93c7bea`，取所需源文件、配置和许可证，逐个核验 Git blob。已经配有 OpenCV/Ceres 开发包的环境可省略 deb 准备步骤和 `-DSTAGED_USR`。私有前缀示例针对这块板的 Jammy/OpenCV 4.5 ABI。

```bash
project="$HOME/Desktop/ATTUE"
recipe="$project/experimental/openvins"
run="$project/data/run_20261122_140146_46230_6600f109"
build_dir="$(mktemp -d /tmp/attue-openvins-XXXXXXXX)"
python3 "$recipe/prepare_build.py" source "$build_dir/src"
python3 "$recipe/prepare_build.py" debs "$build_dir/deps"
prefix="$build_dir/deps/prefix/usr"
export LD_LIBRARY_PATH="$prefix/lib:$prefix/lib/$(gcc -dumpmachine)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -S "$recipe" -B "$build_dir/build" -DOPENVINS_SOURCE="$build_dir/src" \
    -DSTAGED_USR="$prefix" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O1 -g0 -DNDEBUG"
cmake --build "$build_dir/build" --target attue_vio_replay -j4
cd "$project"
python3 -B -m attue.euroc "$run" "$build_dir/dataset" --first-cap 2025 --last-cap 3062
python3 "$recipe/prepare_config.py" "$build_dir/src" "$build_dir/dataset" "$build_dir/config"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$build_dir/build/attue_vio_replay" \
    "$build_dir/dataset" "$build_dir/config/estimator_config.yaml" "$build_dir/trajectory.csv" >"$build_dir/replay.log" 2>&1
python3 "$recipe/compare_run.py" "$run" "$build_dir/dataset" "$build_dir/trajectory.csv" \
    "$build_dir/comparison.json" --engine-log "$build_dir/replay.log"
```

复现遮罩对照时可在同一环境继续运行以下命令。

```bash
PYTHONPATH="$project" python3 -B "$recipe/prepare_masks.py" "$run" "$build_dir/dataset" "$build_dir/masks"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$build_dir/build/attue_vio_replay" \
    "$build_dir/dataset" "$build_dir/config/estimator_config.yaml" "$build_dir/with_masks.csv" "$build_dir/masks"
```

严格因果对照使用 `prepare_masks.py RUN DATASET NEW_MASK_DIR --past-only`，将不同的遮罩目录和新 CSV 路径传给同一个回放程序。每次保留遮罩目录的 `mask_report.json` 核查有效覆盖率。

导出器校正原 RGB K6 畸变并裁剪后，向 OpenVINS 提供新的针孔内参和零残余畸变。工厂刚性变换 `T_cam_from_imu` 求逆为其读取的 `T_imu_cam`。相机–IMU 时间偏移暂取 0，使用上游 EuRoC 噪声密度与随机游走作为未标定的占位值。RGB 为滚动快门，当前回放按帧时间处理。配置文件和假设记录由 `prepare_config.py` 生成。遇到未初始化，入口保留 CSV 表头并返回 3；其他输入或构建错误有单独的失败状态。

[OpenVINS v2.7 源码](https://github.com/rpng/open_vins/tree/93adc241390d13e99232652cf05cbe18a93c7bea) · [OpenVINS 标定指南](https://docs.openvins.com/gs-calibration.html)
