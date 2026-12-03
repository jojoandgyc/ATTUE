"""Replay the recorded wheel and exposure clocks without opening devices."""
from collections import deque
from dataclasses import replace
import json
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest

from attue.action_execution import motion_between_exposures, motion_from_feedback
from attue.live_control import Executor
from attue.live_sensor import Person, SensorBatch
from test_action_execution import Intent, Motor
import test_visual_grid_join as visual_join


class ExposureBracketTest(unittest.TestCase):
    def test_right_hand_read_only_supports_historical_exposure(self):
        model = SimpleNamespace(motion=lambda left, right: (left+right, 0.))
        before = (10., 1., 2., True)
        after = (10.26, 0., 0., True)
        with self.assertRaises(ValueError):
            motion_from_feedback([before, after], 10.21, 10.23, model)
        motion, _ = motion_between_exposures([before, after], 10.21, 10.23, model)
        self.assertAlmostEqual(motion[0], .06)
        for rows in ([before], [before, (10.301, 0., 0., True)],
                     [before, (10.26, 0., 0., False)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                motion_between_exposures(rows, 10.21, 10.23, model)

    def test_gap_recovery_requires_live_feedback_and_post_fault_depth(self):
        clock, _, _, _, nav = visual_join.VisualGridJoinTest().setup()
        self.addCleanup(nav.close)
        clock.now = 10.20
        nav.stale_wheel_feedback(clock(), 10.04)
        reason = "wheel_history_gap"
        post_fault = SimpleNamespace(cap=2, depth_exposure_s=10.22)
        clock.now = 10.25
        nav.control_wheels.append((10.08, 0., 0., True))
        self.assertFalse(nav._check_wheel_gap_recovery(post_fault))
        nav.control_wheels.append((10.25, 0., 0., True))
        stale = SimpleNamespace(cap=1, depth_exposure_s=10.19)
        self.assertFalse(nav._check_wheel_gap_recovery(stale))
        self.assertTrue(nav._check_wheel_gap_recovery(post_fault))
        self.assertEqual(nav.execution_read(clock()), (None, reason))
        self.assertEqual(nav.execution_invalidation_at(reason), 10.20)
        states = [row for event, row in nav.log.rows if event == "attue_wheel_state"]
        self.assertEqual([row.get("waiting_for") for row in states if row["phase"] == "waiting"],
                         ["latest_feedback", "post_fault_depth"])
        self.assertTrue(all(row["event_at"] == 10.20 for row in states))

    def test_target_pose_uses_feedback_completed_during_same_navigation_step(self):
        clock, _, _, _, nav = visual_join.VisualGridJoinTest().setup()
        self.addCleanup(nav.close)
        nav.wheels.append((10.,0.,0.,True))
        obs=SimpleNamespace(depth_exposure_s=10.20,pose=(1.,2.,.25))
        clock.now=10.22
        self.assertIsNone(nav._target_pose(10.19,obs))
        nav.feedback(dict(timestamp=10.21,left_rpm=0.,right_rpm=0.))
        self.assertEqual(nav._target_pose(10.19,obs),obs.pose)
        self.assertEqual(tuple(nav.wheels),((10.,0.,0.,True),))
        nav.invalidate_wheels(10.215)
        self.assertIsNone(nav._target_pose(10.19,obs))

    def test_short_gap_recovers_with_fresh_sources_without_waiting_another_poll(self):
        fixture=visual_join.VisualGridJoinTest()
        clock,hub,mapper,front,nav=fixture.setup()
        self.addCleanup(nav.close)
        anchor=fixture.packet()
        mapper.result=fixture.visual(anchor)
        front.batch=SensorBatch((fixture.packet(prepared=True),),(),(),())
        nav.wheels.append((10.05,0.,0.,True))
        nav.step()
        nav.stale_wheel_feedback(10.21,10.05)
        self.assertEqual(nav.execution_read(10.21),(None,"wheel_history_gap"))
        clock.now=10.24
        hub.infrared(None,clock())
        hub._target_head=(2,10.22,(1,2,3))
        depth=fixture.packet(2,10.22,prepared=True)
        person=Person(2,1,10.22,10.24,(1,2,3),(3.2,0.),"valid",(),10.24,10.24)
        front.batch=SensorBatch((depth,),(person,),(),())
        nav.feedback(dict(timestamp=10.23,left_rpm=0.,right_rpm=0.))
        # The polling batch does not contain this feedback, so the old pose
        # join rejects the gap. Only the actually completed sample bridges it.
        self.assertEqual(tuple(nav.wheels),((10.05,0.,0.,True),))
        nav.step()
        route,reason=nav.execution_read(clock())
        self.assertIsNone(reason)
        self.assertEqual((route.plan.cap,route.plan.map_stamp,route.plan.target_stamp),(2,10.22,10.22))
        motor=Motor()
        cfg=SimpleNamespace(max_rpm=80,acceleration_rpm_s=80,deceleration_rpm_s=120)
        control=Executor(motor,nav.current.model,cfg,nav,nav.log,threading.Event(),Intent,None,clock=clock)
        control.not_before=10.21
        control.history.extend(nav._wheel_snapshot_for_exposures())
        motor.guard=control.guard
        control.tick()
        self.assertGreater(min(control.last_pair),0)
        self.assertEqual(motor.commands[-1].capture_id,2)


class RecordedWheelTimeBindingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from continuous_follow.navigation_runtime import WheelModel, motion_since

        root = Path(__file__).resolve().parents[1]
        logs = (root / directory / "run_20261123_172936_6bff8676" / "events.jsonl"
                for directory in ("recorded_runs", "runs"))
        source = next((path for path in logs if path.is_file()), None)
        if source is None:
            raise unittest.SkipTest("ATTUE 17:29 capture is unavailable")
        by_kind = {}
        with source.open() as events:
            for line in events:
                row = json.loads(line)
                by_kind.setdefault(row["event"], []).append(row)
        cls.events = by_kind
        start = by_kind["attue_start"][0]
        cls.start = start["emitted_at"]
        cls.model = WheelModel(**start["config"]["wheel_model"])
        cls.old_motion = staticmethod(motion_since)

    def feedback_at(self, received_at):
        return [(e["sampled_at"], e["left_rpm"], e["right_rpm"], True)
                for e in self.events["attue_feedback"] if e["read_completed_at"] <= received_at]

    def capture(self, event, cap):
        return next(row for row in self.events[event] if row["cap"] == cap)

    def test_cap1398_uses_already_received_history(self):
        visual = self.capture("attue_map", 1398)
        raw = self.capture("attue_control_view", 1399)
        wheels = self.feedback_at(visual["published"])
        start, end = visual["exposure"], raw["exposure"]
        earlier = next(row for row in reversed(wheels) if row[0] <= start)
        later = next(row for row in wheels if row[0] > start)
        self.assertAlmostEqual(start-earlier[0], .212059, places=6)
        self.assertAlmostEqual(later[0]-start, .001235, places=6)
        with self.assertRaises(ValueError):
            self.old_motion(wheels, start, end, self.model, max_interval_sec=.60)
        movement, _ = motion_between_exposures(wheels, start, end, self.model)
        self.assertEqual(movement, (0., 0., 0.))

    def test_current_feedback_cannot_use_a_later_sample_before_it_arrives(self):
        stop = next(row for row in self.events["attue_execution_finished"]
                    if row["reason"] == "wheel_history_gap" and row["cap"] == 1190)
        plan = self.capture("attue_plan", 1190)
        now = stop["t"]
        wheels = self.feedback_at(now)
        first_after = next(row for row in self.events["attue_feedback"]
                           if row["sampled_at"] > now)
        self.assertAlmostEqual(now-self.start, 40.635158, places=6)
        self.assertAlmostEqual(now-wheels[-1][0], .163473, places=6)
        self.assertAlmostEqual(first_after["sampled_at"]-wheels[-1][0], .247792, places=6)
        with self.assertRaises(ValueError):
            motion_from_feedback(wheels, plan["map_exposure"], now, self.model)
        with self.assertRaises(ValueError):
            motion_between_exposures(wheels, plan["map_exposure"], now, self.model)
        motion_from_feedback(self.feedback_at(first_after["read_completed_at"]),
                             plan["map_exposure"], first_after["read_completed_at"], self.model)

    def test_motion_veto_keeps_its_original_stamp_until_a_fresh_route(self):
        fixture = visual_join.VisualGridJoinTest()
        clock, hub, mapper, frontend, nav = fixture.setup()
        self.addCleanup(nav.close)
        nav.current.model = self.model
        nav.epoch = (1, 7)

        def comparison(a, b):
            previous, observed = [self.capture("attue_map", cap) for cap in (a, b)]
            clock.now = observed["emitted_at"]
            nav.wheels = deque(self.feedback_at(clock()), maxlen=48)
            nav._wheel_comparison = tuple(SimpleNamespace(cap=row["cap"],
                depth_exposure_s=row["exposure"], pose=row["pose"], inliers=row["inliers"],
                resolution=.05) for row in (previous, observed))
            nav._check_wheel_vision()

        reason = "wheel_vision_disagreement"
        comparison(843, 856)
        fault_at = clock()
        self.assertAlmostEqual(fault_at-self.start, 29.103370, places=6)
        self.assertFalse(nav.wheel_agrees)
        comparison(856, 862)
        self.assertFalse(nav.wheel_agrees)
        comparison(862, 869)
        self.assertTrue(nav.wheel_agrees)
        self.assertAlmostEqual(clock()-self.start, 29.581366, places=6)

        ticks = [e for e in self.events["attue_tick"]
                 if 29.125 <= e["t"]-self.start <= 39.199 and e["reason"] == reason]
        self.assertEqual(len(ticks), 186)
        fresh = self.capture("attue_control_view", 921)
        for tick in ticks:
            if clock() <= tick["t"] < fresh["published"]:
                clock.now = tick["t"]
                self.assertEqual(nav.execution_read(clock()), (None, reason))
                self.assertEqual(nav.execution_invalidation_at(reason), fault_at)

        clock.now = fresh["published"]
        nav.wheels = deque(self.feedback_at(clock()), maxlen=48)
        anchor = self.capture("attue_map", fresh["visual_anchor_cap"])
        raw = fixture.packet(anchor["cap"], anchor["exposure"])
        nav.visual = mapper.result = replace(fixture.visual(raw), epoch=7, pose=tuple(anchor["pose"]))
        nav.visual_history.append(nav.visual)
        nav.poses.append((anchor["exposure"], nav.visual.pose))
        ready = fixture.packet(fresh["cap"], fresh["exposure"], prepared=True)
        delivery = next(row for row in self.events["range_delivery"]
                        if row["source"]["capture_id"] == 917 and row["publication"] == "published")
        metric_stamp = delivery["source"]["sampled_at"]
        # This fixture supplies clear cells and a bound metric position. The
        # capture, exposure, delivery, pose and wheel clocks are recorded.
        person = Person(917, 1, metric_stamp, delivery["emitted_at"], (1, 2, 3),
                        (3.2, 0.), "bound", (), delivery["emitted_at"], delivery["emitted_at"])
        frontend.prepared = ready
        frontend.batch = SensorBatch((ready,), (person,), (), ())
        hub._target_head = (917, metric_stamp, (1, 2, 3))
        hub.infrared(None, clock())
        nav.step()
        route, hazard = nav.execution_read(clock())
        self.assertIsNone(hazard)
        self.assertEqual(route.plan.cap, 921)
        self.assertEqual(route.plan.map_stamp, fresh["exposure"])
        self.assertEqual(route.plan.target_stamp, metric_stamp)
        relevant = [row for event, row in nav.log.rows if event == "attue_wheel_state"
                    and row["phase"] != "waiting"]
        self.assertEqual([row["phase"] for row in relevant],
                         ["fault", "evidence_recovered", "route_ready"])
        self.assertTrue(all(row["event_at"] == fault_at for row in relevant))


if __name__ == "__main__":
    unittest.main()
