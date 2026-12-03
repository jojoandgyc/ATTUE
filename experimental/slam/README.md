# RGB-D 关键帧图 SLAM 后端

这里实现并在 RK3588 上运行了一个可保存、重新装载并检索的稀疏关键帧地图。相邻关键帧的相对位姿来自已经实跑的 OpenVINS，较早的场景重新进入视野时，由独立的 RGB-D 观测建立额外的位姿约束。各段世界原点互相独立。地图中三维点属于可重复识别的纹理特征，通行净空由深度占据地图处理。

板端有 OpenCV 4.13、SciPy 1.8 和 PCL 1.12，系统中未找到 RTAB-Map 的程序、运行库或现有 apt 候选。因此本目录采用独立 OpenCV/SciPy 后端，下面的实测结果只覆盖这个实现。参考 [RTAB-Map 项目](https://github.com/introlab/rtabmap)、[OpenCV PnP 的坐标定义](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html) 和 [SciPy 稀疏稳健最小二乘](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html)。

## 同一次实车录像中的三张独立地图

输入为 2026-11-22 14:01 的 Gemini 335 单路彩色降采样灰度、同采集配对的配准深度和真实 OpenVINS 色帧曝光位姿。以已录帧序号每五张保留一张作测试。建图与检索均使用原厂 K6 参数将灰度整流到理想彩色平面，在对应全分辨率配准深度采样 3×3 邻域。色深曝光仍有亚毫秒偏差，本实验把一对图像作为一个 RGB-D 观测。场景中的人物仅在曝光时已有最近 200 毫秒内的人框可用时受到显式遮挡。

| 原录制 CAP | 建图关键帧 | 相邻里程计边 | 非相邻视觉边 | 关键帧路径，优化前 / 后 | 最大关键帧位置修正 | 单参考 / 双参考持出定位 |
|---|---:|---:|---:|---|---:|---|
| 1–987 | 29 | 28 | 12 | 2.041 / 2.278 m | 13.8 cm | 7/7、7/7 |
| 1008–1923 | 21 | 20 | 0 | 6.473 / 6.473 m | 小于 0.001 mm | 4/5、1/5 |
| 2025–3062 | 23 | 22 | 4 | 7.440 / 7.476 m | 3.75 cm | 4/5、4/5 |

**现场闭环的边界。** 上表 16 条视觉边均有正反向 PnP 和两帧真实深度支持，时间间距至少 5 秒，原始里程计在中间累计走过至少 1 米。程序还单独统计“离开后返回”的证据，要求两端视觉距离在 1 米以内，中间相对起点的最远位移比两端距离至少多 0.65 米。本次符合该条件的边为 0。末段 CAP2786 和 CAP2981 的视觉端点只差 0.12 米，112 个几何内点，中间里程计位置距起点最远约 0.33 米。它说明同一处环境仍然可见，不能据此证明车辆走了一大圈。中段包括门口 CAP1851，没有非相邻约束通过，优化后的路线与原始里程计基本重合。

**独立重载。** `relocalize.py` 只读取待定位 RGB-D 和已经保存的地图，不读取待定位 CAP 的 VIO、轮速或初始位姿。它要求两个以上地图关键帧的解在 0.30 米、6° 内一致，拒绝分离的竞争区域。同次录像内与查询隔开小于 1 秒的参考帧不参与。第一段图在 CAP1008–3062 的 59 张查询里确认 2 张。CAP1047、1080 均有 7 个参考帧支持，最佳匹配分别是 194、144 个内点，双帧三维观测的残差中位数分别为 3.29、4.01 厘米。它们只在第一段之后不久。第二段图在 CAP2025–3062 的 29 张查询上确认 0 张。门口 CAP1851 的持出帧也未定位成功。持出和跨段测试都来自同一趟录像。这里没有外部位姿真值、跨日验证或在线设备时延证据。

## 图怎样形成

- 每帧保存带深度的 ORB 描述子、理想彩色像素和相机系三维点。用固定多索引二值直方图检索前八个较早的关键帧，检索不使用车的位置。
- 双向描述子比率匹配后，从两帧各自的三维点对另一帧像素分别运行 RANSAC PnP。只有投影误差、实测三维坐标、视野内覆盖和两方向变换均一致的候选可以进入图。重复观测不能作为外部真值。
- 图固定第一帧，在 SE(3) 上对位置及旋转残差执行稳健稀疏最小二乘。里程计和视觉权重为当前原型的经验值。对照路径直接由同一组相邻里程计测量组成。真实位置误差、哪张图更准，要靠另有真值的录制判断。
- 文件 `map.npz` 独立保存校准后的 K、关键帧设备时间、优化位姿、特征坐标和描述子。以 `allow_pickle=False` 重新读取。单段地图约 0.57–1.04 MB。图和稀疏地图存储为离线实验，目前没有在线增量求解线程或车辆驱动接口。

## 在板端重算

从 `~/Desktop/ATTUE` 执行。建图脚本将报告和地图写入所选输出目录。

```sh
RUN=~/Desktop/rk_car_runtime_module/run_continuous_follow_logs/run_20261122_140146_46230_6600f109
POSE=experimental/openvins/results/history_1401
OUT=experimental/slam/results/1401
for SEG in cap1-987 cap1008-1923 cap2025-3062; do
  OPENBLAS_NUM_THREADS=1 python3 -m experimental.slam.graph "$RUN" "$POSE/$SEG" --output "$OUT/$SEG"
done
OPENBLAS_NUM_THREADS=1 python3 -m experimental.slam.relocalize "$RUN" "$OUT/cap1-987/map.npz" --caps 1008 3062 --output "$OUT/first_map_later_sessions.json"
OPENBLAS_NUM_THREADS=1 python3 -m experimental.slam.relocalize "$RUN" "$OUT/cap1008-1923/map.npz" --caps 2025 3062 --output "$OUT/middle_map_last_segment.json"
python3 -m experimental.slam.map_overview "$OUT" "$POSE" "$OUT/overview.png"
python3 -m unittest experimental.slam.test_graph -v
```

每段 `report.json` 保存逐约束刚体变换、几何误差、运动范围、图优化前后数据，以及持出查询的结果。严格双参考重载 JSON 同时保留所有未匹配帧。自动测试包含已知三维旋转与平移、错误深度反例、合成闭环对相邻里程计漂移的修正，以及重载后相互冲突的参考帧拒绝。合成闭环仅检验优化器实现。

![同一次实录的三段稀疏地图与轨迹](results/1401/overview.png)

