"""Deterministic recovery through real navigation and simulated paired writes."""
from dataclasses import replace
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_active_search_pipeline as active
import test_fast_control_handoff2124 as handoff
import test_localization_execution_recovery as localization
import test_visual_grid_join as visual_join
from attue.live_control import Executor
from attue.live_sensor import Person, SensorBatch
from test_action_execution import Intent, Model
from test_search_execution_recovery import PairedSearchMotor


def mapping_at(previous, cap, stamp, epoch, pose):
    return replace(previous, cap=cap, epoch=epoch, color_device_us=round(stamp*1e6),
                   depth_device_us=round(stamp*1e6), color_exposure_s=stamp,
                   depth_exposure_s=stamp, published_at=stamp, pose=pose, color_pose=pose)


class MotionRecoveryAdmissionTest(unittest.TestCase):
    def late_full_plan(self, fault="localization_restarting"):
        fixture = handoff.FastControlHandoffTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        previous = fixture.mapper.result

        def feedback_at(stamp):
            fixture.clock.now = stamp
            fixture.ctl.feedback()
            fixture.hub.infrared(None, stamp)

        feedback_at(10.02)
        epoch = 1
        if fault == "localization_restarting":
            epoch = 2
            fixture.mapper.result = mapping_at(previous, 1, 10.02, epoch, None)
            fixture.nav.step()
        elif fault == "wheel_history_gap":
            fixture.nav.invalidate_wheels(fixture.clock())
        else:
            fixture.nav._publish(None, fault)
        fixture.ctl.tick()
        self.assertEqual(fixture.motor.confirmed_pair, (0, 0))

        feedback_at(10.06)
        fixture.offer(wait=False)
        fixture.mapper.result = mapping_at(previous, 2, 10.06, epoch, (0., 0., 0.))
        plan = fixture.nav.planner.plan

        def delayed_plan(*args, **kwargs):
            result = plan(*args, **kwargs)
            for stamp in (10.11, 10.16, 10.21, 10.24):
                feedback_at(stamp)
            fixture.offer(wait=False)
            for stamp in (10.29, 10.34):
                feedback_at(stamp)
            return result

        with patch.object(fixture.nav.planner, "plan", delayed_plan):
            fixture.nav.step()
        fixture.wait_for_continuation()
        feedback_at(10.35)
        return fixture, feedback_at

    def test_fresh_continuation_recovers_after_full_plan_expired(self):
        f, feedback = self.late_full_plan()
        self.assertEqual(f.nav.route.plan.cap, 2)
        self.assertLess(f.nav.route.plan.valid_until, f.clock())
        route, reason = f.nav.read(f.clock())
        self.assertIsNone(reason)
        self.assertEqual((route.plan.cap, route.plan.reason), (3, "fresh_remaining_route"))
        self.assertAlmostEqual(route.plan.valid_until, 10.49)
        for stamp in (10.35, 10.40):
            if stamp != f.clock():
                feedback(stamp)
            f.ctl.tick()
            self.assertGreater(min(f.motor.confirmed_pair), 0)
        self.assertEqual(f.ctl.not_before, 10.02)
        self.assertEqual(f.ctl.execution.route.plan.map_stamp, 10.24)
        feedback(10.45)
        f.mapper.result = mapping_at(f.mapper.result, 4, 10.45, 3, None)
        f.nav.step()
        f.ctl.tick()
        self.assertEqual(f.motor.confirmed_pair, (0, 0))
        self.assertEqual(f.ctl.not_before, 10.45)

    def test_continuation_recovers_after_wheel_fault_and_expired_full_plan(self):
        for fault in ("wheel_history_gap", "wheel_vision_disagreement"):
            with self.subTest(fault=fault):
                f, feedback = self.late_full_plan(fault)
                route, reason = f.nav.read(f.clock())
                self.assertIsNone(reason)
                self.assertEqual((route.plan.cap, route.plan.reason), (3, "fresh_remaining_route"))
                f.ctl.tick()
                self.assertGreater(min(f.motor.confirmed_pair), 0)
                feedback(10.40)
                f.ctl.tick()
                self.assertGreater(min(f.motor.confirmed_pair), 0)
                self.assertEqual(f.ctl.not_before, 10.02)

    def test_late_full_plan_recovery_requires_valid_result_and_current_permission(self):
        for hazard in ("no_pose", "expired_result", "pause", "front_ir", "new_contact", "camera_change"):
            with self.subTest(hazard=hazard):
                f, feedback = self.late_full_plan()
                if hazard == "no_pose":
                    f.nav.visual = replace(f.nav.visual, pose=None)
                elif hazard == "expired_result":
                    with f.nav._continuations._condition:
                        result = f.nav._continuations._result
                        f.nav._continuations._result = replace(result, completed_at=10.50)
                    feedback(10.51)
                elif hazard == "pause":
                    f.hub.operator("gesture_paused")
                elif hazard == "front_ir":
                    f.hub.infrared("front_ir", f.clock())
                elif hazard == "new_contact":
                    cells = f.grid.copy()
                    cells.fill(1)
                    f.offer(wait=False, metric=False, cells=cells)
                else:
                    f.generation += 1
                    f.offer(wait=False)
                f.ctl.tick()
                self.assertEqual(f.motor.confirmed_pair, (0, 0))

    def test_navigation_wheel_fault_polling_does_not_move_first_barrier(self):
        for reason in ("wheel_history_gap", "wheel_vision_disagreement"):
            with self.subTest(reason=reason):
                fixtures = localization.LocalizationExecutionRecoveryTest()
                f = fixtures.fixture()
                f.until(10.02)
                if reason == "wheel_history_gap":
                    f.nav.invalidate_wheels(10.02)
                else:
                    f.nav._publish(None, reason)
                f.ctl.tick()
                f.until(10.20)
                f.ctl.tick()
                f.until(10.244)
                f.nav._publish(fixtures.route(f, 10.06))
                for stamp in (10.244, 10.294):
                    f.until(stamp)
                    f.ctl.tick()
                    self.assertGreater(min(f.ctl.last_pair), 0)
                self.assertEqual(f.ctl.not_before, 10.02)

    def test_wheel_invalidations_reject_pre_event_evidence_even_without_a_tick(self):
        fixtures = localization.LocalizationExecutionRecoveryTest()
        f = fixtures.fixture()
        f.until(10.02)
        f.nav.invalidate_wheels(f.clock())
        f.until(10.244)
        f.nav._publish(fixtures.route(f, 10.01))
        f.ctl.tick()
        self.assertEqual(f.ctl.last_pair, (0, 0))
        self.assertEqual(f.ctl.not_before, 10.02)
        f.until(10.26)
        f.nav._publish(fixtures.route(f, 10.06, cap=3))
        f.ctl.tick()
        self.assertGreater(min(f.ctl.last_pair), 0)
        f.until(10.27)
        f.nav.invalidate_wheels(f.clock())
        f.ctl.tick()
        self.assertEqual(f.ctl.last_pair, (0, 0))
        self.assertEqual(f.ctl.not_before, 10.27)

    def test_measured_wheel_vision_disagreement_uses_comparison_time(self):
        fixture = visual_join.VisualGridJoinTest()
        clock, hub, mapper, frontend, nav = fixture.setup()
        self.addCleanup(nav.close)
        motor, model = PairedSearchMotor(clock), Model()
        cfg = SimpleNamespace(max_rpm=80, acceleration_rpm_s=80, deceleration_rpm_s=120)
        ctl = Executor(motor, model, cfg, nav, nav.log, threading.Event(),
                       Intent, nav.current.motion_since, clock=clock)
        motor.guard = ctl.guard

        def frame(cap, stamp, x, ready_cap, ready_stamp, wheel_stamps, metric):
            raw = fixture.packet(cap, stamp)
            pose = (x, 0., 0.)
            frontend.raw = raw
            mapper.result = replace(fixture.visual(raw), pose=pose, color_pose=pose)
            ready = fixture.packet(ready_cap, ready_stamp, prepared=True)
            frontend.prepared = ready
            person = Person(ready_cap, 1, ready_stamp, clock(), (1, 2, 3), (3.2, 0.),
                            "bound", (), clock(), clock())
            rows = tuple(dict(timestamp=t, left_rpm=0., right_rpm=0., accepted=True)
                         for t in wheel_stamps)
            frontend.batch = SensorBatch((ready,), (person,) if metric else (), (), rows)
            hub.infrared(None, clock())
            nav.step()

        clock.now = 10.
        ctl.feedback()
        frame(1, 10., 0., 1, 10., (10.,), True)
        ctl.tick()
        self.assertGreater(min(motor.pair), 0)
        clock.now = 10.02
        ctl.feedback()
        frame(2, 10.017, .20, 3, 10.018, (10.02,), False)
        self.assertEqual(nav.reason, "wheel_vision_disagreement")
        ctl.tick()
        self.assertEqual(motor.pair, (0, 0))
        for stamp in (10.06, 10.11, 10.16, 10.20, 10.244):
            clock.now = stamp
            ctl.feedback()
            hub.infrared(None, stamp)
            if stamp == 10.20:
                ctl.tick()
        frame(4, 10.06, .20, 4, 10.06, (10.06, 10.11, 10.16, 10.20, 10.244), True)
        self.assertTrue(nav.wheel_agrees)
        ctl.tick()
        self.assertGreater(min(motor.pair), 0)
        self.assertEqual(ctl.not_before, 10.02)

    def search_reset(self, *, valid_wheels=True, loss_before_reset=False, ir_order=None):
        f = active.ActiveSearchPipelineTest()
        f.setUp()
        self.addCleanup(f.nav.close)
        f.motor = PairedSearchMotor(f.clock)
        f.ctl.motor = f.motor
        f.motor.guard = f.ctl.guard

        def cycle(center=None, **kwargs):
            f.hub.wheel(dict(timestamp=f.clock(), left_rpm=0., right_rpm=0.),
                        accepted=valid_wheels)
            return f.cycle(center, **kwargs)

        cycle(.15)
        if ir_order == "before_reset":
            self.assertEqual(cycle(infrared="front_ir", callback=False), (0, 0))
            self.assertEqual(f.ctl.last_hazard, "front_ir")
            self.assertEqual(f.ctl.not_before, 10.05)
        if loss_before_reset:
            cycle()
        reset_at = f.clock()
        f.mapping_epoch = 2
        f.mapper.result = mapping_at(f.mapper.result, f.cap+1, reset_at, 2, None)
        if loss_before_reset:
            # The motion tick can miss the reset status entirely.
            with patch.object(f.ctl, "tick"):
                cycle(callback=False, map_updated=False)
        else:
            self.assertEqual(cycle(callback=False, map_updated=False), (0, 0))
        if ir_order == "after_reset":
            self.assertEqual(cycle(infrared="front_ir", callback=False, map_updated=False), (0, 0))
            self.assertEqual(f.ctl.last_hazard, "localization_restarting")
        return f, cycle

    def test_current_loss_authorizes_bounded_search_after_stationary_reset(self):
        f, cycle = self.search_reset()
        for stamp in (10.10, 10.15):
            left, right = cycle()
            route = f.nav.route.plan
            self.assertEqual(route.action, "search_left")
            self.assertEqual(route.target_stamp, 10.)
            self.assertAlmostEqual(route.map_stamp, stamp)
            self.assertEqual(route.authority_stamp, stamp)
            self.assertAlmostEqual(route.valid_until, stamp+.25)
            self.assertLess(left*right, 0)
            self.assertLess(left, right)
        self.assertEqual(f.ctl.not_before, 10.05)

    def test_search_reset_without_confirmed_stationary_wheels_holds(self):
        f, cycle = self.search_reset(valid_wheels=False)
        self.assertEqual(cycle(), (0, 0))
        self.assertEqual(f.nav.reason, "waiting_for_search_pose")

    def test_pre_reset_loss_is_rejected_even_if_executor_missed_reset_status(self):
        f, cycle = self.search_reset(loss_before_reset=True)
        self.assertLess(f.ctl.not_before, f.nav.localization_reset_at())
        self.assertEqual(cycle(callback=False), (0, 0))
        self.assertEqual(f.nav.reason, "waiting_for_post_reset_search_evidence")

    def test_stationary_recovery_obeys_a_new_ir_veto_and_cannot_reuse_old_sighting(self):
        f, cycle = self.search_reset()
        self.assertNotEqual(cycle(), (0, 0))
        self.assertEqual(cycle(infrared="front_ir"), (0, 0))
        self.assertGreater(f.ctl.not_before, 10.05)
        self.assertEqual(cycle(), (0, 0))
        self.assertNotEqual(cycle(.5), (0, 0))

    def test_redetect_after_ir_and_reset_requires_new_positive(self):
        for new_owner in (False, True):
            for order, reset_at in (("before_reset", 10.10), ("after_reset", 10.05)):
                with self.subTest(new_owner=new_owner, order=order):
                    f, cycle = self.search_reset(ir_order=order)
                    self.assertEqual(f.nav.localization_reset_at(), reset_at)
                    self.assertEqual(f.ctl.not_before, reset_at)
                    pairs = []
                    for stamp in (10.15, 10.20):
                        pairs.append(cycle())
                        plan = f.nav.route.plan
                        self.assertEqual(plan.action, "search_left")
                        self.assertEqual(plan.target_stamp, 10.)
                        self.assertAlmostEqual(plan.authority_stamp, stamp)
                    self.assertEqual(pairs, [(0, 0), (0, 0)])
                    self.assertEqual(f.ctl.last_hazard, "search_sighting_revoked_by_ir")
                    self.assertAlmostEqual(f.ctl.not_before, 10.10)

                    target = active.target

                    def updated_target(cap, stamp):
                        event = target(cap, stamp)
                        if new_owner:
                            event["target"]["track_id"] = 6
                            event["candidates"][0]["track_id"] = 6
                        return event

                    with patch.object(active, "target", updated_target):
                        self.assertGreater(min(cycle(.5)), 0)
                        self.assertGreater(min(cycle(.5)), 0)
                    self.assertEqual(f.ctl.execution.route.plan.target_id, (1, 3, 6 if new_owner else 5))
                    self.assertIsNone(f.ctl.execution.route.plan.search_recovery_at)

    def test_new_search_sweep_obstacle_revokes_after_recovery(self):
        f, cycle = self.search_reset()
        self.assertNotEqual(cycle(), (0, 0))
        f.grid = f.grid.copy()
        f.grid.fill(1)
        self.assertEqual(cycle(), (0, 0))
        self.assertEqual(f.nav.route.plan.reason, "search_sweep_blocked")
        self.assertIsNone(f.ctl.execution)


if __name__ == "__main__":
    unittest.main()
