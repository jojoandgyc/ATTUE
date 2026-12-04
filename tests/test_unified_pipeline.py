"""Drive the new production map and wheel writer with sensor batches and a fake dual-wheel link."""
from dataclasses import dataclass, replace

import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from attue.live_sensor import LiveSensorHub, Person, SensorBatch
from attue.perception import GRID_SHAPE
from attue.unified_motor import UnifiedExecutor
from attue.unified_session import UnifiedNavigation
from attue.unified_routes import _solve
from test_unified_execution import Axle
from test_unified_routes import wait_for


def test_board_entry_selects_forward_cruise_for_unified_navigation_only():
    from attue import live_board

    config = SimpleNamespace(info={})
    with patch.object(live_board, "preflight", return_value=config), patch.object(
            live_board, "run_board", return_value=0) as driver:
        for options, expected in (([], 24), (["--forward-cruise-rpm", "65"], 65),
                                  (["--navigation", "legacy"], None)):
            assert live_board.main(["--drive", *options]) == 0
            assert driver.call_args.args[1].info["forward_cruise_rpm"] == expected
            assert driver.call_args.args[1].info.get("moving_follow_enabled", False) == (expected == 65)
            assert driver.call_args.args[1].info["forward_follow_accel_scale"] == (1.25 if expected else 1.)


@dataclass
class Intent:
    sequence: int
    behavior: str
    session_id: int
    left_rpm: int
    right_rpm: int
    issued_at: float
    expires_at: float
    reason: str
    capture_id: int
    depth_timestamp: float
    stop: bool


class Wire:
    def __init__(self, time):
        self.clock = time
        self.sent = []
        self.executor = None
    def feedback(self):
        speeds = (self.sent[-1].left_rpm,self.sent[-1].right_rpm) if self.sent else (0,0)
        return dict(timestamp=self.clock(),left_rpm=speeds[0],right_rpm=speeds[1])
    def write(self,intent):
        if not intent.stop:
            self.executor.guard(intent,pair_start=True)
            self.executor.guard(intent)
        self.sent.append(intent)
        return dict(dispatched=True,acknowledged=True,kind="stop" if intent.stop else "speed")


def test_slow_global_replan_keeps_acknowledged_pairs_until_pause(tmp_path):
    t = [10.]
    clock = lambda: t[0]
    events = []
    log = SimpleNamespace(emit=lambda event, **kw:events.append((event,kw)))
    model = Axle()
    hub = LiveSensorHub({},clock,ir_stop_enabled=False)
    hub._epoch(1)
    hub.operator(None)
    ident = (19,1,2)
    hub._target_head = (100,10.,ident)
    world = UnifiedNavigation(hub,dict(camera_x_m=1.,camera_y_m=0.,camera_height_m=.93,
                                      pitch_down_deg=5.,roll_indicator_deg=0.),log,tmp_path,
                              wheel_model=model,scene_archive=False,clock=clock)
    wire = Wire(clock)
    cfg = SimpleNamespace(max_rpm=60,acceleration_rpm_s=100,deceleration_rpm_s=100)
    writer = UnifiedExecutor(wire,model,cfg,world,log,threading.Event(),Intent,None,clock=clock)
    wire.executor = writer
    entered, released = threading.Event(), threading.Event()
    def delayed(goal, *args, **options):
        if goal.cap==101:
            entered.set()
            assert released.wait(4.)
        return _solve(goal,*args,**options)
    cells = np.full(GRID_SHAPE,-1,dtype=np.int8)
    def update(cap, *, with_map=False):
        writer.feedback()
        p = Person(cap,1,clock(),clock(),ident,(4.,0.),"measured",(),clock(),clock())
        packet = SimpleNamespace(cap=cap,camera_generation=1,depth_exposure_s=clock(),
                                 depth_mm=np.full((8,8),6000,np.uint16),
                                 prepared_layers=(cells,cells,np.zeros_like(cells,bool),None))
        batch = SensorBatch((packet,) if with_map else (), (p,), (), hub.take_motion()[1])
        with patch.object(world.frontend,"poll",return_value=batch):
            world.step()
    with patch("attue.unified_routes._solve",delayed):
        world.routes.start()
        try:
            t[0]+=.05
            update(100,with_map=True)
            wait_for(lambda: world.routes.latest() is not None)
            first = world.routes.latest()
            writer.tick()
            assert wire.sent[-1].left_rpm>0 and wire.sent[-1].session_id==19
            t[0]+=.06
            update(101)
            assert entered.wait(4.)
            for _ in range(3):
                writer.tick()
                t[0]+=.06
                writer.feedback()
            assert len(wire.sent)>=3 and all(not cmd.stop for cmd in wire.sent)
            released.set()
            wait_for(lambda:world.routes.latest().revision>first.revision)
            writer.tick()
            assert not wire.sent[-1].stop
            hub.operator("gesture_paused")
            assert writer.urgent_stop_reason(clock())=="gesture_paused"
            writer.tick()
            assert wire.sent[-1].stop and wire.sent[-1].reason=="gesture_paused"
            t[0]+=.06
            hub.operator(None)
            writer.feedback()
            writer.tick()
            assert wire.sent[-1].stop
            assert any(k=="attue_global_route" and row["source_exposure"]==10.05 for k,row in events)
        finally:
            released.set()
            world.routes.close()


def test_same_turn_keeps_writing_when_a_visible_person_leaves_the_frame():
    from dataclasses import replace
    from attue.unified_routes import UnifiedRoutePlanner
    from test_unified_routes import SCOPE, START, frame, goal

    t = [10.]
    clock = lambda: t[0]
    planner = UnifiedRoutePlanner(clock=clock)
    state = SimpleNamespace(routes=planner, world=SimpleNamespace(epoch=SCOPE, pose_at=lambda _: (0., 0., 0.)),
                            motion_scope=lambda _: ("run", SCOPE, None))
    wire = Wire(clock)
    events = []
    writer = UnifiedExecutor(wire, Axle(), SimpleNamespace(max_rpm=24, acceleration_rpm_s=100, deceleration_rpm_s=60),
                             state, SimpleNamespace(emit=lambda event, **kw: events.append((event, kw))),
                             threading.Event(), Intent, None, clock=clock)
    wire.executor = writer
    planner.start()
    try:
        visible = replace(goal(kind="follow", xy=(0., 0.)), heading=.6)
        submit = dict(session_id="run", epoch=SCOPE, pose=START)
        planner.submit(visible, None, **submit)
        writer.history.append((t[0], 0., 0., True))
        writer.tick()  # Acknowledge initial standstill before the first depth arrives.
        assert wire.sent[-1].stop
        planner.submit_near_map(frame(at=t[0]-.01), epoch=SCOPE)
        wait_for(lambda: planner.latest() is not None)
        assert planner.latest().reason == "global_first_leg"
        for kind in ("follow", "align", "search", "search", "follow"):
            t[0] += .055
            prior = wire.sent[-1]
            writer.history.append((t[0], prior.left_rpm, prior.right_rpm, True))
            planner.submit(replace(visible, mode=kind, evidence_at=t[0], valid_until=t[0]+1.2),
                           None, **submit)
            writer.tick()
        requested = [row for event, row in events if event == "attue_tick"][1:]
        assert len(requested) == 5 and all(row["left_rpm"] < 0 < row["right_rpm"] for row in requested)
        assert len(wire.sent) >= 3 and all(not cmd.stop for cmd in wire.sent[1:])
        assert planner.error is None
    finally:
        planner.close()


def test_turn_handoff_uses_only_remaining_angle_instead_of_mode_or_original_heading():
    import math
    from attue.planner import Pose, Segment
    from attue.unified_execution import GlobalRoute
    from attue.unified_routes import _supports_remaining_route
    from test_unified_routes import SCOPE, START, goal

    for sign in (-1., 1.):
        angle = lambda degrees: math.radians(degrees)*sign
        initial = replace(goal(kind="align", xy=(0., 0.)), heading=angle(12.))
        route = GlobalRoute("run", SCOPE, 1, 1, START, (Segment(0., angle(12.)),),
                            10.5, source_goal=initial)
        # Five degrees have already been executed. The old seven degrees
        # remain useful when a newly observed loss calls for a longer sweep.
        pose = Pose(0., 0., angle(5.))
        def supported(heading):
            return _supports_remaining_route(route, replace(initial, mode="search", heading=angle(heading)), pose)
        assert supported(65.) and supported(12.)
        assert not supported(9.) and not supported(5.) and not supported(-30.)


def test_published_first_leg_can_be_traced_to_both_exposures(tmp_path):
    from test_unified_first_leg import CONTEXT, stopped
    from test_unified_routes import SCOPE, frame, goal

    clock = lambda: 10.
    events = []
    log = SimpleNamespace(emit=lambda name, **row: events.append((name, row)))
    hub = LiveSensorHub({}, clock, ir_stop_enabled=False)
    mount = dict(camera_x_m=1., camera_y_m=0., camera_height_m=.93,
                 pitch_down_deg=5., roll_indicator_deg=0.)
    nav = UnifiedNavigation(hub, mount, log, tmp_path, wheel_model=Axle(), scene_archive=False, clock=clock)
    nav.routes.start()
    try:
        nav.routes.submit(replace(goal(), cap=41), None, **CONTEXT)
        nav.routes.set_motion(stopped(9.99))
        nav.routes.submit_near_map(replace(frame(at=9.98), cap=42), epoch=SCOPE)
        wait_for(lambda: any(row.get('phase') == 'first_leg_published' for _, row in events))
        trace = next(row for _, row in events if row.get('phase') == 'first_leg_published')
        offer = next(row for name, row in events if name == 'attue_global_route' and row['segments'])
        assert (trace['cap'], trace['source_cap'], trace['route_revision']) == (41, 42, offer['revision'])
    finally:
        nav.routes.close()


def test_same_capture_review_can_redirect_a_stationary_search(tmp_path):
    from attue.live_sensor import LossSearch, VisibleBearing
    from test_perception import MOUNT

    at = [9.9]
    events = []
    hub = LiveSensorHub(MOUNT, lambda: at[0], ir_stop_enabled=False)
    hub.operator(None)
    hub.image(1, 10., 1, np.ones((2, 2), np.uint8))
    nav = UnifiedNavigation(hub, MOUNT, SimpleNamespace(emit=lambda name, **row: events.append((name, row))),
                            tmp_path, wheel_model=Axle(), scene_archive=False, clock=lambda: at[0])
    owner = (1, 1, 1)
    person = Person(1, 1, 10., 10.01, owner, (3., -.4), 'valid', (), 10., None, rgb_exposure_s=10.)
    at[0] = 10.05
    with patch.object(hub, 'map_navigation_inputs', return_value=(owner, None, None, None)), \
         patch.object(nav.frontend, 'poll', return_value=SensorBatch((), (person,), (), [(10., 0., 0., True)])):
        nav.step()

    at[0] = 10.22
    left_box = VisibleBearing(3, 1, owner, 10.2, 10.21, -.3)
    trial = LossSearch(1, owner, 1, 10., 1, 3, 10.2, 10.21, observed=True,
                       evidence_kind='candidate_pending', search_bearing=left_box)
    fallback = replace(trial, direction=-1, search_bearing=None)
    batch = SensorBatch((), (), (), [(10.1, 0., 0., True), (10.2, 0., 0., True)])
    with patch.object(nav.frontend, 'poll', return_value=batch), \
         patch.object(hub, 'map_navigation_inputs', side_effect=[(None, loss, None, None)
                                                                for loss in (trial, fallback, fallback)]):
        for _ in range(3):
            nav.step()

    delivered = [row for name, row in events if name == 'attue_world_target' and row['cap'] == 3]
    assert [(r['direction'], r['steering_cap']) for r in delivered] == [(1, 3), (-1, None)]
    assert all(r['evidence_at'] == 10.2 for r in delivered)
    assert nav.routes._input.goal.direction == -1


def test_board_launch_from_real_rgbd_publications_through_shutdown(tmp_path):
    import json
    import time
    from contextlib import nullcontext
    from attue import live_board as board
    from test_perception import W, H, binding, target

    class Source:
        error = None
        def __init__(self, root, parser, log, hub, **unused):
            self.hub = hub
            self.ready = threading.Event()
            self.done = threading.Event()
        def start(self):
            calibration = binding()
            calibration.pop("native_depth_binding")  # Registered RGB-D stream only.
            assert self.hub.bind_camera(1, calibration, lambda:1)
            self.hub.operator(None)
            self.ready.set()
            self.capture = threading.Thread(target=self.feed, daemon=True)
            self.capture.start()
        def feed(self):
            rgb = np.zeros((H,W,3),np.uint8)
            depth = np.full((H,W),6000,np.uint16)
            depth[20:100,88:148] = 2400
            cap = 1
            last_seen = None
            while not self.done.is_set():
                t = time.monotonic()
                timing = dict(capture_generation=1,source_monotonic=t,color_capture_monotonic=t,
                              depth_capture_monotonic=t,color_device_us=round(t*1.e6),
                              depth_device_us=round(t*1.e6),timestamp_source="color:global,depth:global")
                self.hub.image(cap,t,1,rgb)
                self.hub.depth(t,1,depth,timing)
                obs = target(cap,t)
                # Keep the detector alive through both the last metric's
                # remaining approach time and the subsequent heading search.
                if 15 <= cap < 51:
                    obs["target"].update(status="searching",detected=False,bbox=None,
                                         last_seen_at=last_seen,reason="no_real_detection")
                    obs["candidates"] = []
                else:
                    last_seen = t
                self.hub.target(obs["target"],obs["candidates"])
                cap += 1
                self.done.wait(.05)
        def close(self):
            self.done.set()
            self.capture.join(2.)

    class Motor:
        communication_fault = None
        feedback_recovery_active = False
        def __init__(self, parser, navigation, stopping, log):
            self.pair = (0,0)
        def open(self): pass
        def close(self): pass
        def set_gesture_paused(self, value): pass
        def write(self, intent):
            if not intent.stop:
                self.motion_guard(intent)
                self.motion_pair_guard(intent)
                self.motion_guard(intent)
            self.pair = (intent.left_rpm,intent.right_rpm)
            return dict(acknowledged=True,dispatched=True,kind="stop" if intent.stop else "speed")
        def feedback(self):
            return dict(timestamp=time.monotonic(),left_rpm=self.pair[0],right_rpm=self.pair[1])

    # Resolve native configuration only. Both device owners and the output directory
    # are replaced before the production entry point runs.
    cfg = board.preflight(board.LEGACY, ir_stop_enabled=False)
    cfg.parser.set("motor", "rs485_port", str(tmp_path / "disconnected-test-port"))
    with patch.object(board,"ROOT",tmp_path), patch.object(board,"preflight",return_value=cfg), \
            patch.object(board,"shared_owners",return_value=nullcontext()), \
            patch("attue.live_sensor.SensorSession",Source), \
            patch("attue.electronic_parking.ParkingBoardMotor", side_effect=Motor) as simulated_motor:
        result = board.main(["--drive","--duration","3.8","--no-ir-stop","--no-pointcloud",
                             "--no-scene-archive","--no-vio-archive"])
    simulated_motor.assert_called_once()
    run, = (tmp_path/"runs").iterdir()
    events = [json.loads(line) for line in (run/"events.jsonl").read_text().splitlines()]
    assert result==0, (run/"terminal.json").read_text()
    assert any(e["event"]=="attue_global_route" and e["segments"] for e in events)
    assert any(e["event"]=="attue_write" and e["receipt"]["kind"]=="speed"
               and e["receipt"]["acknowledged"] and (e["left_rpm"] or e["right_rpm"]) for e in events)
    modes = [e["mode"] for e in events if e["event"]=="attue_global_route" and e["segments"]]
    assert "search" in modes and "follow" in modes[modes.index("search")+1:]
    assert json.loads((run/"terminal.json").read_text())["stop_acknowledged"]


def test_turn_compensated_person_goal_reaches_wheel_writer_after_leftward_coast():
    from attue.planner import Pose
    from attue.unified_routes import UnifiedRoutePlanner, _MapHistory
    from test_turning_trial_bearing import TurningTrial
    from test_unified_routes import frame

    trial = TurningTrial()
    trial.post(2, 10.18, .36)
    trial.post(3, 10.78, .64)
    _, _, goal = trial.verdict()
    pose = Pose(*goal.pose)
    now = [trial.now]
    clock = lambda: now[0]
    planner = UnifiedRoutePlanner(clock=clock)
    planner.submit(goal, None, session_id='trial', epoch=goal.epoch, pose=pose)
    evidence = _MapHistory(.10).update(frame(at=now[0]), goal.epoch, 1)
    segments, reason, _ = _solve(goal, pose, evidence, ())
    assert len(segments) == 1 and segments[0].distance == 0 and segments[0].angle < 0
    with planner._cv:
        assert planner._publish(planner._input, segments, pose, reason, goal.valid_until, 1)

    state = SimpleNamespace(routes=planner, world=SimpleNamespace(epoch=goal.epoch, pose_at=lambda _: goal.pose),
                            motion_scope=lambda _: ('trial', goal.epoch, None))
    bus = Wire(clock)
    config = SimpleNamespace(max_rpm=24, acceleration_rpm_s=100, deceleration_rpm_s=60)
    writer = UnifiedExecutor(bus, Axle(), config, state, SimpleNamespace(emit=lambda *a, **kw: None),
                             threading.Event(), Intent, None, clock=clock)
    bus.executor = writer
    # The last STOP has an ACK, but the wheels are still coasting to the left.
    writer.last_pair = (0, 0)
    writer.last_write = now[0] - .2
    for left, right in [(-11, 0), (-4, 0)]:
        writer.history.append((now[0]-.001, left, right, True))
        writer.tick()
        assert writer.last_pair == (0, 0)
        now[0] += .06

    writer.history.append((now[0]-.001, 0., 0., True))
    writer.tick()
    assert bus.sent[-1].left_rpm > 0 > bus.sent[-1].right_rpm
    assert writer._acknowledged_route.source_cap == goal.cap
