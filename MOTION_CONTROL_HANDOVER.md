# ATTUE 跟随运控交接：改动、设计依据与代码注释

**范围：** 本次对话实际落地的五组改动：接触溯源、近距去噪、曝光级 TF、连续换线、会话容错。接手前已有的回滚与扫掠策略另列。项目根目录为 `/home/topeet/Desktop/ATTUE`；当前目录没有 `.git`，清单按对话修改记录和现有源码核对，不是 Git diff。交接轮只新增本文和 README 入口，未改运控代码、未启动实车。

从 [运控架构](MOTION_CONTROL_ARCHITECTURE.md) 看设计契约，从 [实车说明](FIELD_TEST.md) 看台架和现场流程；本文用于定位修改点、复跑和接手排障。

## 1. 当前目标与不可破坏的约束

- **减少软件自己插入的 STOP。** 候选是否合格、旧动作是否仍安全、是否收到双轮回执、会话是否存活，是四个不同状态。不能用一个 `hold` 代替，也不能让一个失败的新候选自动撤回安全的旧动作。
- **选路按新证据触发，不设固定 10 Hz 上限。** 10 Hz 是中途尝试，最后已撤掉；控制仍以 20 Hz、定时读取轮速以 100 ms 为目标，不承诺硬实时。轮速新鲜度 150 ms 不放宽；历史曝光只使用已收到并可信的实测夹逼，不跨真实断档补值。地图／目标的既有准入年龄仍为 250／350 ms，旧动作有独立的有限时间和实测距离／角度预算。
- **验收看真回执。** 安全同向换线时，两段之间不额外插 STOP；停车后，安全证据重新齐备起 **1 秒内**收到 `attue_write.receipt.kind=speed`、`dispatched=true`、`acknowledged=true` 且至少一侧请求 RPM 非零的双轮回执。`attue_plan`、`attue_execution_admitted`、单侧 ACK、补读、STOP ACK 都不算。回执证明驱动收到指令，不等同于机械已动或已停，实测轮速单独核对。
- **独立安全保护照旧。** 红外、手势、实测障碍、必要扫掠区未知、真实反馈或定位失效、相机／身份／坐标权属变化、不明确半写和硬件故障仍能阻止运动。不靠放宽这些约束、伪造时间、重放速度或拼接无依据位姿来减停顿。

### 接手前已有、不是本轮新增

| 策略 | 位置与继承边界 |
|---|---|
| `event_fenced_body_alignment_v1` | `attue/evidence_retention.py`、`attue/live_alignment.py`、`attue/live_session.py`：真实轮速断档隔离旧坐标，仍可在满足既有覆盖及授权的条件下做短局部对中。 |
| `shared_sweep_evidence_v1` | `attue/latest_raw.py`、`attue/route_handoff.py`、`attue/live_planner.py`、`attue/swept_geometry.py`：同 CAP／曝光／栅格几何共用扫掠证据；纯贴边不算驶入未知格，实测占据仍按闭边界检查。 |
| `verified_coast_for_depth_only_v1`（旧导航）、`verified_coast_for_coordinates_v2`（统一地图） | [recover_guarded_partial()](attue/pair_withdrawal.py#L167) 在确认 STOP 和两笔双零后发布过渡实测读数到深度历史。统一地图核对采样间隔、坐标来源和轮速范围，合格时保留物理坐标。运控仍撤销旧路线并切换动作会话。见 `retained_coast_samples` 和 `attue_partial_resume_floor.coordinates_retained`。 |

## 2. 接触溯源：把挡路格查回原始深度

**原因。** 19:14:39 实录命中 CAP519 保留占据，但旧日志只有全图近距计数和栅格来源，无法将挡路格连到原始像素。先加只读溯源，不先改碰撞阈值。

| 文件与入口 | 修改、设计和关键注释 |
|---|---|
| [attue/contact_trace.py](attue/contact_trace.py) **新增**：`ContactTrace`、`describe_frame()`、`_sample_hits()` | `--trace-contact` 打开后台追踪。记录进入栅格生产的实际帧、三值栅格、轮速参考、必要净空检测点视野、近车身最多 32 个命中格。每格记支持采样数、深度极值代表像素、毫米深度、注册与原 RGB 像素、车轴三维点、命中规则及最多 5×5 深度邻域。注释强调「原栅格已经标占据才复算；缺点不补；不是导航叠加图」。容量 8 的队列使用非阻塞提交，满了丢弃并计数，电机不反读诊断。 |
| [attue/evidence_retention.py](attue/evidence_retention.py)：`RetainedSources`、`provenance(trace=...)`、`trace_pose()` | 从真正重叠的历史格中选一个来源最早的代表，附参考时间、格中心与格宽。注释说明「首个占据来源不是最后一次命中」「轮速配准位姿不是视觉位姿」，缺配准时不拼坐标。 |
| [attue/latest_raw.py](attue/latest_raw.py)：`contact_world_patch()`、`_sweep()`；[attue/swept_geometry.py](attue/swept_geometry.py)：`result_for_hit()` | 接入 `retained_world_patch`；历史坐标不是当前车体格行列。新增字段只为诊断，不参加碰撞判定。 |
| [attue/live_control.py](attue/live_control.py)：`local_sweep()`；[attue/live_session.py](attue/live_session.py)：`Navigation.step()` | 将代表格挂到路线／控制扫掠的 `witness` 和规划的 `blocker_source`；规划增加相机代次。不能让历史格冒充当前曝光。 |
| [attue/live_frontend.py](attue/live_frontend.py)：`_grid()`、`start()`、`close()`；[attue/live_board.py](attue/live_board.py)：`preflight()`、`main()`、`run_board()` | 启停追踪、传递 CLI 与配置。默认关闭，和视觉追踪及场景快照独立；上游未栅格化的帧不能靠诊断恢复。 |
| [scripts/audit_contact_trace.py](scripts/audit_contact_trace.py) **新增**：`audit()`、`_classify()` | 按代次、CAP、原曝光关联历史格，区分再次命中、明确空闲、未知、未对齐、参考系切换；有视野信息时细分未知。注释明确「出画掩码中的 1 不是障碍」「只匹配几何重叠的来源格」。单格重投影不证明整个扫掠可通行。 |

事件：`attue_contact_trace_frame`、`attue_contact_trace_summary`、`attue_contact_trace_error`、`attue_sweep_veto.witness`、`attue_plan.blocker_source`。查原始像素前先看 `source_trace_available`、`hit_cells_omitted`、追踪和总事件丢弃计数。`low_witness_fov_zlib_b64` 按 `floor_witness_heights_m` 内所有必需高度表达视野，不是净空证据。

## 3. 近距去噪与双高度净空：历史与即时证据分开

**设计。** 350 mm 是配准深度的光轴 Z，不是车头到障碍物的距离，不做硬截断。孤立回波仍参与当帧避障，只限制其沉积到长期占据。8 cm 低位检查保留，新增 12 cm 检查，两者和真实地面回波都满足才判空；实测障碍及遮挡优先。

| 文件与入口 | 修改、设计和关键注释 |
|---|---|
| [attue/map_depth_filter.py](attue/map_depth_filter.py) **新增**：`isolated_samples()` | 在 5×5 真实图像邻域寻找与中心深度相差不超过 25 mm 的有效邻点，少于 4 个才标孤立。注释强调图像边界外的点、深度空洞不会贡献支持。 |
| [attue/live_mapping.py](attue/live_mapping.py)：`MappingInput.history_isolated`、`prepare_history_candidates()`、`_current_layers()`、`_StaticHistory.merge()` | 给仅由孤立短回波支撑的格标掩码；独立回波或人体语义保护该格。无短回波时不额外投影；掩码不改即时栅格。被标记格的点不进入三维静态历史候选。Native 和 NumPy 共享净空条件。 |
| [attue/evidence_retention.py](attue/evidence_retention.py)：`_Pending`、`_observe_frame()`、`update()` | 依据真实轮速已对齐帧判断重叠，250 ms 窗口内连续命中至少跨 100 ms 才写入固定占据。未确认的孤立格只在历史输入置 `-1`，**不写 `0`，不清旧占据**；即时障碍输出仍用未删减证据。换参考或断掉连续命中不会伪造重复支持。 |
| [attue/perception.py](attue/perception.py)：`floor_witness_heights()`、`floor_witness_mask()`、`make_grid()` | 无深度时只算几何视野，有深度时检验射线支撑。高射线不能替代低射线，更不能替代真地面；未开启第二高度的旧入口保留旧行为。 |
| [attue/live_pointcloud.py](attue/live_pointcloud.py)：`_points()`；[attue/live_frontend.py](attue/live_frontend.py)：`_grid()`；[attue/live_board.py](attue/live_board.py)：`preflight()` | 诊断 PLY 也做近距邻域筛查；前端只把候选掩码交历史层。正常板端默认启用 350 mm 和 8／12 cm。PLY 不授权车轮。 |
| [attue/contact_trace.py](attue/contact_trace.py)、[scripts/audit_follow_stalls.py](scripts/audit_follow_stalls.py) | 追加 `isolated_history_candidate`；`attue_map_near_filter` 和 `near_history_filter` 报告候选、暂缓、入图和未对齐；`history_result=null` 不是净空。 |

CAP523 挡路区域用原标定复算，在 8、12、16 cm 的低位检测均不可见。没有 CAP519 原深度，不能证明新去噪一定会过滤那次回波；空间成簇或持续命中的异常也可能仍被保留。

## 4. 坐标与 TF：同一曝光下的几何链

**设计。** 驱动轴中点 `base_link` 采用右手系 X 前、Y 左、Z 上，左转偏航为正；原生相机光学轴 X 右、Y 下、Z 前。`T_parent_from_child` 将 child 点转到 parent。配准深度已经在彩色光学系，不能再施加原生深度→彩色标定。有效局部链是 `local-odom-g…-e… → base_link → camera_color_optical → 原生深度／陀螺／加速度计`；可选分支没有可靠标定就缺席，不补单位阵。

| 文件与入口 | 修改、设计和关键注释 |
|---|---|
| [attue/spatial_frames.py](attue/spatial_frames.py) **新增**：`RigidEdge`、`TransformTree`、`sensor_tree()`、`route_frame_matches()`、平面变换与 `validate_wheel_axes()` | 刚体旋转、单父、连通和标定绑定校验；工厂平移 mm 转 m。动态 TF 只在自己的会话、代次和曝光有效；读取端以常数规模元数据校验，不在写前投影图像。轮速模型符号检查只是软件合约，不等价于已现场确认接线。 |
| [attue/live_sensor.py](attue/live_sensor.py)：`configure_spatial_frames()`、`bind_camera()`、`bind_imu_calibration()`、`take_frame()`；[attue/live_board.py](attue/live_board.py) | 实车入口开启严格 TF；相机绑定和可选 IMU 重资格时生成静态树，随 `MappingInput.sensor_tf`、`imu_generation` 固定。重绑不可借旧代次校准。 |
| [attue/live_mapping.py](attue/live_mapping.py)：`LocalMapper.__init__()`、`process()`、`MappingResult.imu_check_applied` | 核对曝光树与安装标定，视觉增量按相同安装坐标变换；只有相机代次、IMU 提供者代次及校准一致且区间有数据时，才以陀螺校核视觉转角。不用加速度替代平移，也不重复融合校核结果。 |
| [attue/perception.py](attue/perception.py)、[attue/live_handoff.py](attue/live_handoff.py)、[attue/evidence_retention.py](attue/evidence_retention.py)、[attue/live_pointcloud.py](attue/live_pointcloud.py)、[attue/local_odometry.py](attue/local_odometry.py)、[attue/live_planner.py](attue/live_planner.py) | 共用光学轴变换、平面组合／逆变换、局部 odom 命名或目标投影，减小同一公式多处实现的符号风险。点云能用统一轴和同曝光位姿放置，但不同参考原点仍要经过可信桥接。 |
| [attue/live_session.py](attue/live_session.py)：`_observation_tf()`、`_route_frame_matches()`；[attue/route_handoff.py](attue/route_handoff.py)：`refresh_route()`、`_restart_stopped_follow()`；[attue/live_control.py](attue/live_control.py)：`Route.tf` | 普通路线绑定会话、里程计代次、CAP、原深度曝光；发布／读取／执行核对。续段用新深度和实测轮速重建同一代次的变换，或继承同一曝光；日志字段不刷新旧时间。普通输入缺 TF 不冒充旧动作的故障；实际 epoch 或权属失效仍独立处理。 |

事件：`attue_tf_static`、`attue_tf_epoch`、`attue_tf_route_source`、`attue_map.imu_check_applied`、`attue_plan.frame_id`、`attue_execution_admitted.tf_session_id`。这不是 ROS broadcaster，也没有经过验证的全局 `map→odom`。点云中的端点是三维的，但普通板端 `odom←base_link` 运动模型仍为平面 SE(2)；诊断 PLY 不是闭环控制地图。断档后只在有可信重叠或实测运动支撑时桥接，不把多个原点的 PLY 强拼起来。

## 5. 连续换线：约束交接，不约束选路频率

**原因。** 原实现一旦收到另一条走法，可能仅因转向、曲率或新段预算不同，就在两侧寄存器之间撤回旧意图，引入零速和回滚。另有暂时缺 TF、缺对中准备、候选太短或反馈补读迟到的问题。改法是令候选失败止于候选层，让原速度明确通过自己的安全检查后再继续或替换。

| 文件与入口 | 修改、设计和关键注释 |
|---|---|
| [attue/live_board.py](attue/live_board.py)：`preflight()`、`run_board()`、`clocked_loop()` | 撤掉板端固定 10 Hz，标记 `on_new_evidence`／`checked_pair_replacement_v1`。写对之前用真实时钟检查是否该补读；两侧都没写的安全推迟不消耗速度写槽。返回同一所有者重算新意图，不重放。补读日志记录请求、开读、完成和是否真正触发优先停。 |
| [attue/live_session.py](attue/live_session.py)：`_publish()`、`execution_read_for_write()`、`step()` | 将缺新深度、目标测距、视觉锚点或位姿变换等等待与执行撤销分开。候选 TF 不符，记 `waiting_for_pose_transform`，不自动否定已接受 TF；旧 epoch 真失效仍禁止。只有对中替代不可用时，才回退到独立检查过的普通平移动作。 |
| [attue/live_control.py](attue/live_control.py)：`_hold_requests_stop()`、`_preview_replacement()`、`_accept()`、`_resolve()`、`tick()` | 同相机、同目标、同 epoch 且同向的普通平移，只有新曲线能给出可写的非零对才接替；新曲线太短、写槽未到或需刷新反馈时，由旧动作按自身预算继续检查。预览暂存并还原旧动作和限速状态；即使新动作 RPM 与旧对数值相同，也发真实新速度对，不能用旧回执冒充新回执。`no_viable_sweep` 仅是**替代路线未知**时不能一概撤回旧动作；旧动作自己扫入必要的未知仍停。 |
| [attue/live_control.py](attue/live_control.py)：`_guard_candidate()`、`guard()`、`_reserve_feedback_for_pair()` | 同事务不混两套 RPM；安全新弧线到达不单凭转向或预算不同拆对。仍用新证据校验原实测／请求制动扫掠；实测障碍、权属变化、明确停距／反转过渡、红外、真实过期等保留原保护。注释强调「新路线的方向与预算不等于当前事务的方向与预算」「已过首轮不得用补读绕开原半写隔离」。 |
| [scripts/audit_follow_stalls.py](scripts/audit_follow_stalls.py) | 增加选路／连续性配置和 `pair_feedback_refresh` 汇总。保留对计划、准入、执行和 wire 回执的分段，不把长期零速比例等同于系统卡死。 |

事件：`attue_execution_admitted.replaces`、`attue_candidate_not_admitted`（`stage=replacement`）、`attue_pair_deferred`、`attue_pair_feedback_refresh`、`attue_priority_hold`。两侧之间的实测危险仍可能触发半写回滚；仅看到软件 `replaces` 无法证明硬件已无缝接上。

## 6. 会话容错：小故障不结束会话，真正失证不继续驱动

**设计。** 优先隔离非权威的失败候选和单条坏样本；确实失去通信时停住并在唯一串口所有者内有界恢复。没有双轮停稳证明就不给新运动权，且不盲目吞未知异常或不停重启设备。

| 文件与入口 | 修改、设计和关键注释 |
|---|---|
| [attue/continuation_worker.py](attue/continuation_worker.py)：`on_error`；[attue/live_session.py](attue/live_session.py)：`start_continuation()`、`_continuation_error()`、`read()`、`_ordinary_execution_read()` | 失败附在对应候选，当前修订的错误由工作线程记 `attue_continuation_rejected`，不在电机线程抛出。注释说明「失败的是可选建议，不是已授权几何」。普通规划仍运行，旧动作不续期；独立危险照常撤回。 |
| [attue/live_control.py](attue/live_control.py)：`WheelFeedbackRejected`、`feedback()`、`wheel_feedback_deadline()`；[attue/live_board.py](attue/live_board.py)：`clocked_loop()` | 对完整状态读的坏时钟、重复、倒序、过时样本，拒绝计入历史并短间隔补读；不刷新上一笔。超过原 150 ms 或有独立危险仍优先停；轮速异常越界、RTU 错误和设备报错不是这类软错误。计数和日志区分坏样本及恢复。 |
| [attue/live_recovery.py](attue/live_recovery.py) **新增**：`LinkRecovery`、`_link_proof()` | 仅消费底层实际可识别的读／写恢复。核对恢复成功、左右 STOP 均确认、响应隔离、零状态故障；有触发序号就必须与本次一致。底层最后一笔快照不算后续独立零速；之后两笔可信双零、间隔最多 300 ms 才完成。握手重来或读数不合格打断证明，不延长原截止。上层每次最多 6 秒、10 秒最多启动 2 次，底层既有截止不增加。 |
| [attue/live_control.py](attue/live_control.py)：`fence_motor_recovery()`、`confirm_motor_recovery()`、`tick()`；[attue/live_board.py](attue/live_board.py)：`clocked_loop()`、`shutdown_motor()` | 清旧动作和轮速授权，隔离握手／滑行样本；停稳后只把最后验证样本作为新基线，且新路线必须在停稳确认后采集。恢复期间不尝试普通写对；结束时让已有独占握手先在截止内处理，再走终止 STOP 及独立停稳证明，不把握手状态冒充运动回执。 |
| [attue/live_board.py](attue/live_board.py)：`StopFlag`、`handle_signals()`、`run_board()`；[scripts/audit_follow_stalls.py](scripts/audit_follow_stalls.py) | `exit_reason` 区分 `duration_elapsed`、`stop_requested`、`SIGINT` 等信号、`fault`；停车 ACK、机械停稳和故障列表独立保存。审计增加续段失败、坏时钟恢复和链路各阶段。退出原因表示触发来源，仍要看收尾是否另有故障。 |

事件：`attue_feedback_rejected`、`attue_feedback_clock_recovered`、`attue_feedback.published_to_navigation`、`attue_motor_write_quarantined`、`attue_recovery` 的 `quarantined → link_verified → standstill_verified`、`attue_recovery_stillness`、`deadline_exhausted`、`rate_exhausted`；最后检查 `terminal.json`。底层不可验证的通信错误、无法停稳、硬件故障、不可归因半写依然终止运动；**不是对任意异常承诺自动续跑**。

## 7. 三趟实录：定位案例，不当新版验收

时间均相对各自 `attue_start`。三趟归档均写有 `duration_elapsed` 和空故障列表，不是崩溃；长期 STOP 是到时结束前的症状。

| 实录 | 已证实的停顿链路 | 未证实的部分 |
|---|---|---|
| [18:27:39](runs/run_20261127_182739_335f597e/events.jsonl) | 22 笔非零双轮回执，最后 **13.1182 s**。约 13.17 s 轮速／视觉车身边缘误差 61.4 mm，超 50 mm；14.164 s 恢复转向仅右侧写完并撤销，14.540 s 验证停稳。14.5406–59.9493 s 的 342 条计划全停：248 观测过期、86 扫掠未知、8 转搜受阻。旧回滚漏给深度历史 14.233／14.300 s 真读数，离线补回支持 CAP417／420 对齐。 | 原误差来源、两侧之间究竟哪条更新撤销尚未查明。加回历史或修纯贴边不保证该场景恢复。 |
| [19:14:39](runs/run_20261127_191439_1dbff5fc/events.jsonl) | 20 笔非零回执，最后 **18.0186 s**。18.104 s 制动扫掠命中 CAP519 占据，18.126 s STOP ACK。CAP519 同时钟全图近距像素中央为 472，前后序列 0／450／472／386／0；CAP523 挡路格附近 7×7 低位检测点出画。18.10402–60.03203 s 的 175 条计划全停：114 过期、60 指向 CAP519 的保留占据、1 转搜受阻。 | CAP519 原深度未留存，不能认定真物体、深度异常或具体像素；首次来源标签不表示后来没重复命中。两次写撤销在首侧前，不能拿本趟当半写回滚验收。 |
| [20:31:31](runs/run_20261127_203131_f0a8b307/events.jsonl) | 16 笔非零回执，最后 **39.0473 s**。39.153 s 软件换线无 STOP，但新动作未获双轮回执；39.3147 s 请求补读时最近反馈已约 166 ms，之后真实相邻反馈隔约 395 ms，39.4706 s STOP ACK。40.443 s 轮速证据恢复；39.3825–59.9931 s 的 51 条计划全停：44 过期、7 断档后扫掠未知。共 67/530 个反馈间隔超过 150 ms、21 次里程计 epoch 变化，诊断点云 14 段。60.0133 s 正常到时。 | 不是 TF 候选不符，也不是 CAP519 那类保留占据直接停车。补读开销和定位重启尚需复测；普通换线修复不能代替真断档保护，也不能证明这批实录已经恢复。 |

## 8. 文件索引与回归

- **新增运行模块（4）：** `attue/contact_trace.py`、`attue/map_depth_filter.py`、`attue/spatial_frames.py`、`attue/live_recovery.py`。**新增审计脚本（1）：** `scripts/audit_contact_trace.py`。
- **本轮有实质修改的既有运行模块（16）：** `attue/continuation_worker.py`、`attue/evidence_retention.py`、`attue/latest_raw.py`、`attue/live_board.py`、`attue/live_control.py`、`attue/live_frontend.py`、`attue/live_handoff.py`、`attue/live_mapping.py`、`attue/live_planner.py`、`attue/live_pointcloud.py`、`attue/live_sensor.py`、`attue/live_session.py`、`attue/local_odometry.py`、`attue/perception.py`、`attue/route_handoff.py`、`attue/swept_geometry.py`。另外修改了已有审计脚本 `scripts/audit_follow_stalls.py`。`attue/evidence_map.py` 曾被补丁触达，但没有实质代码变更。没有改动 `.legacy-runtime` 中的驱动实现。
- **文档：** 新增 `MOTION_CONTROL_ARCHITECTURE.md`；扩充 `FIELD_TEST.md` 的溯源、去噪、接替和恢复；README 增加架构与本交接的索引。本交接概括了重要新增代码注释及其约束，原注释仍留在对应函数旁。

| 测试文件 | 性质与覆盖 |
|---|---|
| [test_contact_trace.py](tests/test_contact_trace.py) | 新增：真实深度支持、原始邻域、历史重命中和清除、队列上限、旧日志无像素时不补证。 |
| [test_map_depth_filter.py](tests/test_map_depth_filter.py) | 新增：瞬态孤立回波当帧仍挡车、不留永久格、持续／成簇可靠点仍保留、空洞不清旧占据、两种栅格实现与双高度。 |
| [test_spatial_frames.py](tests/test_spatial_frames.py) | 新增、后续更新：光学→车轴→局部 odom、左右符号、错会话／代次／曝光、相机／IMU 重绑、带 TF 的续段、坏入站候选不取消有效旧路线。保留可选限频的组件测试，不等于板端仍限频。 |
| [test_motion_continuity_203131.py](tests/test_motion_continuity_203131.py) | 新增：旧对双 ACK 后新对无 STOP 接替、短候选不抢占、同位置真危险会回滚、补读不重发、真超时仍停，并核对 20:31 的实录时间。 |
| [test_session_resilience.py](tests/test_session_resilience.py) | 新增：续段失败隔离、重复样本重读、可识别读／写恢复、回执不重放、新观测、停稳、暂停、错误 STOP／序号证明、截止和次数上限、终止时独占握手。 |
| [test_action_execution.py](tests/test_action_execution.py)、[test_fast_control_handoff2124.py](tests/test_fast_control_handoff2124.py) | 更新旧断言：安全新转向仅因到达不拆双轮事务；明确停命令、身份变化和实测危险仍能撤销。 |
| [test_live_board.py](tests/test_live_board.py) | 补断言区分按时结束和故障退出；保持终止 STOP 与双零证明独立。 |
| [test_partial_stop_continuity_182739.py](tests/test_partial_stop_continuity_182739.py) | 继承：旧半写回滚、深度历史补交、纯贴边、局部证据及 CAP417／420。 |

**验证记录。** 本交接准备阶段重新跑以上五个本轮新增测试文件与 `test_live_board.py`：**48 通过、21 子测试通过**；静态预检 `hardware_opened=false`、`ir_stop_enabled=true`。此前阶段记录：追踪阶段全量 675／43（通过／跳过），去噪 680／43，TF 686／43，连续性全量复跑 697／43。最终容错：专项 40／1，底层恢复测试 67 通过；把实时探索文件单独运行时 3 通过，其余 702／43；合跑数次出现实时探索的反馈／定位时序失败，**不能记成最终全量稳定**。旧 `/tmp/attue-*` 运行产物是临时文件，不作为持久交接依赖。最新版尚无现场回执验收。

## 9. 复跑命令、预期配置与排查顺序

### 9.1 无硬件预检与离线审计

```bash
cd /home/topeet/Desktop/ATTUE
/home/topeet/Desktop/ATTUE/run-attue --check --trace-contact --trace-visual

/usr/bin/python3 -B -m scripts.audit_follow_stalls \
  /home/topeet/Desktop/ATTUE/runs/run_20261127_182739_335f597e --window 14.5406 59.9493
/usr/bin/python3 -B -m scripts.audit_follow_stalls \
  /home/topeet/Desktop/ATTUE/runs/run_20261127_191439_1dbff5fc --window 18.10402 60.03203
/usr/bin/python3 -B -m scripts.audit_follow_stalls \
  /home/topeet/Desktop/ATTUE/runs/run_20261127_203131_f0a8b307 --window 39.3825 59.9931
/usr/bin/python3 -B -m scripts.audit_contact_trace \
  /home/topeet/Desktop/ATTUE/runs/run_20261127_191439_1dbff5fc --source-cap 519
```

新追踪实录改用实际目录和来源 CAP；可加 `--camera-generation` 及 `--timeline` 逐帧核对。旧 CAP519 应报告无来源像素而不是补造。板端入口默认只保留最近 3 个运行目录，复测前先归档要长期保留的日志及相关场景／标定，避免被轮换移入回收站。

| 预检关键值 | 预期 |
|---|---|
| `hardware_opened`、`ir_stop_enabled` | `false`、`true` |
| `contact_trace`、`contact_trace_policy`（使用追踪参数后） | `true`、`bounded_contact_provenance_v1` |
| `map_near_filter_policy`、`map_near_filter_z_mm`、`floor_witness_heights_m` | `isolated_near_history_only_v1`、`350`、`[0.08, 0.12]` |
| `spatial_frame_policy`、`navigation_frame` | `exposure_scoped_tf_v1`、`local_odometry` |
| `route_decision_policy`、`route_decision_max_hz`、`motion_continuity_policy` | `on_new_evidence`、`null`、`checked_pair_replacement_v1` |
| `control_hz`、`wheel_feedback_period_ms`、`speed_pair_min_interval_ms` | `20`、`100`、`50` |
| `resilience_policy`、`motor_link_recovery_deadline_s`、次数窗口 | `bounded_session_recovery_v1`、`6.0`、10 秒内最多 2 次；当前底层反馈窗口 `1.0 s` |

### 9.2 无硬件专项复跑

先初始化项目固定的 legacy runtime，避免 pytest 收集时混导另一份 `continuous_follow`；初始化可能改变工作目录，故执行前切回项目。不能把仅在另一份 runtime 上跑过的结果当作板端验收。

```bash
cd /home/topeet/Desktop/ATTUE
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /usr/bin/python3 -B - <<'PY'
import os
import pytest
from attue.live_board import LEGACY
from attue.legacy_runtime import prepare_runtime

root = '/home/topeet/Desktop/ATTUE'
prepare_runtime(LEGACY)
os.chdir(root)
files = ('test_contact_trace.py', 'test_map_depth_filter.py', 'test_spatial_frames.py',
         'test_motion_continuity_203131.py', 'test_session_resilience.py', 'test_live_board.py')
raise SystemExit(pytest.main(['-q', '-p', 'no:cacheprovider', '--tb=short',
                              *(f'{root}/tests/{name}' for name in files)]))
PY
```

读全量时保留现有的严格时钟断言。若 `test_local_navigation.py` 合跑时依赖的实时探索时序失败，保存完整错误，看反馈／epoch，另起进程复跑该文件；分开报告合跑和单独跑的结果，不降低门槛掩盖。

### 9.3 下一位优先处理

1. **现场复测。** 先按 [实车说明](FIELD_TEST.md) 固定台架验证安全换线不中断、真实红外／障碍及半写仍停、可识别的故障在会话内恢复。不要在车运动时拔插串口注入故障。再同光照、路线、目标走位和归档设置测试，首趟开启 `--trace-contact --trace-visual`；观察追踪丢帧和观测及时率，不把记录负载当算法改善或退化。
2. **若再长停，先定链路。** `terminal.json`／`attue_session_stop` 区分退出和仍在停；`attue_tick → attue_write → attue_feedback` 定位最后实际非零指令及停稳；随后按 `attue_plan_wait`、`attue_plan`、`attue_candidate_not_admitted`、`attue_sweep_veto` 区分上游过期、身份变化、覆盖不足、执行拒绝。若是补读，按 `attue_pair_deferred → attue_pair_feedback_refresh → attue_feedback.status_reads` 拆分开读等待、读耗时和真实样本间隔。若仍无新回执，不声称满足 1 秒目标。
3. **值得继续追的两个根因。** 20:31 的真反馈空窗和视觉 epoch 切换先做测量，分开看采集、队列覆盖、位姿和写前开销；不直接放宽 150 ms 或未知格判据。18:27 的 61.4 mm 偏差按原时间戳、轮速和视觉曝光重新对齐；19:14 的 CAP519 问题等待下一次像素级追踪，无法从旧普通照片补回深度。如果真实断档后新局部证据齐备却仍长期受旧隔离拦截，再区分旧参考隔离与新短动作准入，不提前取消隔离。

**本轮没做的事：** 没替换驱动或控制硬件，没降低既有红外／手势／反馈保护，没生成全局地图或新的实车运行数据；本轮只有文档改动和只读核对。
