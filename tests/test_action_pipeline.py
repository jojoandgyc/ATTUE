"""Real Nav/Hub/Executor execution contracts; deterministic pixels and paired wire.

These are no-device integration cases. Real observation/authority checks and
both register guards run. Simulated feedback is explicitly supplied as measured
input; issuing a command never fabricates a feedback sample.
"""
from dataclasses import replace
import math
import unittest

import numpy as np

import test_fast_control_handoff2124 as fixtures
from attue.latest_raw import PreparedGrid
from attue.live_control import Route
from attue.live_mapping import ORIGIN
from attue.perception import GRID_SHAPE, RESOLUTION


class RegisterMotor(fixtures.PairedMemoryMotor):
    """Keep individual side writes visible, including a cancelled partial pair."""
    def __init__(self, clock):
        super().__init__(clock)
        self.registers = []

    def write(self, intent):
        if not intent.stop:
            self.guard(intent, pair_start=True)
            self.registers.append(("left", intent.left_rpm, intent.sequence))
            if self.between_registers:
                callback, self.between_registers = self.between_registers, None
                callback()
            self.guard(intent)
            self.registers.append(("right", intent.right_rpm, intent.sequence))
        else:
            self.registers.extend((("left", 0, intent.sequence),
                                   ("right", 0, intent.sequence)))
        self.commands.append(intent)
        self.confirmed_pair = (intent.left_rpm, intent.right_rpm)
        return dict(acknowledged=True, source="individual_memory_registers")


@unittest.skipUnless((fixtures.LEGACY / "continuous_follow/navigation_runtime.py").is_file(),
                     "uses the board's pure wheel model; no device fallback")
class ActionPipelineTest(unittest.TestCase):
    def fixture(self):
        f = fixtures.FastControlHandoffTest()
        f.setUp()
        self.addCleanup(f.doCleanups)
        # Freeze CPU producers after the initial genuine planner publication.
        # The test drives only current caches, state publications and the writer.
        f.nav._continuations.close()
        f.frontend.on_ready = None
        f.frontend.wheel_model = f.model
        motor = RegisterMotor(f.clock)
        motor.guard = f.ctl.guard
        f.motor = f.ctl.motor = motor
        f.ctl.tick()
        self.assertGreater(min(motor.confirmed_pair), 0)
        self.assertTrue(motor.commands[-1].stop is False)
        return f

    def advance(self, f, *, delta=.05, feedback=None, offer=True, **kwargs):
        f.clock.now = round(f.clock.now + delta, 8)
        if feedback is None:
            feedback = f.motor.confirmed_pair
        f.motor.feedback_pair = feedback
        f.ctl.feedback()
        if offer:
            f.offer(wait=False, **kwargs)

    def full_hold(self, f, reason="no_viable_sweep"):
        packet = f.frontend.peek_ready()[0]
        old = f.base
        stamp = packet.depth_exposure_s
        cells = packet.prepared_layers[0]
        plan = replace(old.plan, action="hold", reason=reason, cap=packet.cap,
                       map_stamp=stamp, target_stamp=stamp,
                       valid_until=min(stamp+.25, stamp+.35), decision_stamp=f.clock(),
                       pose_odom=old.plan.pose_odom, distance_m=0., angle_rad=0., path_odom=())
        obs = replace(old.observation, cap=packet.cap, depth_exposure_s=stamp,
                      color_exposure_s=stamp, published_at=f.clock(), grid=cells,
                      static=cells, dynamic=np.zeros(GRID_SHAPE, bool))
        f.nav._publish(Route(plan, obs, cells))

    def test_accepted_action_outlives_both_source_leases_and_600ms_without_retiming(self):
        f = self.fixture()
        original = (f.base.plan.map_stamp, f.base.plan.target_stamp,
                    f.base.plan.valid_until, f.base.observation.depth_exposure_s)
        first = len(f.motor.commands)
        for _ in range(15):
            self.advance(f)
            f.ctl.tick()
            self.assertGreater(min(f.motor.confirmed_pair), 0)
        self.assertGreater(f.clock()-original[0], .60)
        self.assertEqual((f.base.plan.map_stamp, f.base.plan.target_stamp,
                          f.base.plan.valid_until, f.base.observation.depth_exposure_s), original)
        self.assertTrue(f.motor.commands[first:])
        self.assertTrue(all(not command.stop for command in f.motor.commands[first:]))
        self.assertTrue(all(command.issued_at < command.expires_at
                            for command in f.motor.commands[first:]))
        self.assertGreater(max(row[1] for row in f.ctl.history), 0.)

    def test_ordinary_pending_publications_do_not_insert_zero_between_action_writes(self):
        for kind in ("waiting_for_metric_target", "waiting_for_visual_anchor",
                     "stale_or_future_observation", "ordinary_no_result"):
            with self.subTest(kind=kind):
                f = self.fixture()
                for _ in range(8):
                    self.advance(f)
                    if kind == "stale_or_future_observation":
                        stale = replace(f.base.plan, action="hold", reason=kind,
                                        distance_m=0., angle_rad=0., path_odom=())
                        f.nav._publish(replace(f.base, plan=stale))
                    else:
                        f.nav._publish(None, kind)
                    count = len(f.motor.commands)
                    f.ctl.tick()
                    self.assertGreater(min(f.motor.confirmed_pair), 0)
                    self.assertTrue(all(not x.stop for x in f.motor.commands[count:]))

    def test_detector_gap_and_confirmed_loss_do_not_zero_a_finite_accepted_segment(self):
        for explicit_loss in (False, True):
            with self.subTest(explicit_loss=explicit_loss):
                f = self.fixture()
                for _ in range(12):
                    self.advance(f, metric=explicit_loss,
                                 target_detected=not explicit_loss)
                    f.ctl.tick()
                    self.assertGreater(min(f.motor.confirmed_pair), 0)
                self.assertGreater(f.clock()-f.base.plan.target_stamp, .35)

    def test_unknown_new_depth_is_not_an_invented_contact_for_an_accepted_action(self):
        f = self.fixture()
        unknown = np.full(GRID_SHAPE, -1, np.int8)
        for _ in range(8):
            self.advance(f, metric=False, cells=unknown)
            f.ctl.tick()
            self.assertGreater(min(f.motor.confirmed_pair), 0)
        # This consumes the original finite action, not a new unknown-space
        # planner admission or a source-time renewal.
        self.assertEqual(f.base.plan.map_stamp, 10.)
        self.assertGreater(f.clock(), f.base.plan.valid_until)

    def test_frozen_observations_cannot_rearm_action_after_finite_budget(self):
        f = self.fixture()
        stopped = None
        first = len(f.motor.commands)
        # Zero measured wheel response intentionally fails to consume distance.
        # The independent action time budget must still end this attempt.
        for _ in range(185):
            self.advance(f, feedback=(0, 0), offer=False)
            f.hub.infrared(None, f.clock())
            f.ctl.tick()
            if f.motor.confirmed_pair == (0, 0) and stopped is None:
                stopped = f.clock()
            elif stopped is not None:
                self.assertEqual(f.motor.confirmed_pair, (0, 0))
        self.assertIsNotNone(stopped)
        self.assertLessEqual(stopped-f.base.plan.map_stamp, 8.05)
        self.assertTrue(any(x.stop for x in f.motor.commands[first:]))
        self.assertEqual(f.base.plan.map_stamp, 10.)

    def apply_hazard(self, f, kind):
        if kind == "gesture_pause":
            f.hub.operator("gesture_paused")
        elif kind == "terminal_stop":
            f.hub.stop("requested_emergency_stop")
        elif kind == "front_ir":
            f.hub.infrared("front_ir", f.clock())
        elif kind == "new_owner":
            f.clock.now += .001
            f.offer(wait=False, owner=(2, 4, 19))
        elif kind == "new_camera_generation":
            f.clock.now += .001
            f.generation += 1
            f.offer(wait=False)
        elif kind == "localization_epoch":
            f.nav.epoch = (1, 2)
            f.nav._publish(None, "localization_restarting")
        elif kind == "feedback_epoch":
            f.nav.invalidate_wheels(f.clock())
        elif kind == "wheel_vision_disagreement":
            f.nav.wheel_agrees = False
            f.nav._publish(None, "wheel_vision_disagreement")
        elif kind == "fresh_planner_hold":
            self.full_hold(f)
        elif kind == "new_near_target":
            f.clock.now += .001
            f.offer(wait=False, distance=1.2)
        elif kind == "new_raw_contact":
            f.clock.now += .001
            cells = f.grid.copy()
            cells[78:82, 32:36] = 1
            f.offer(wait=False, metric=False, cells=cells)
        elif kind == "actual_feedback_stopping_sweep":
            # This contact is beyond the new low-speed command's sweep, but
            # inside the independent real 70-RPM response's braking sweep.
            f.clock.now += .002
            f.motor.feedback_pair = (70, 70)
            f.ctl.feedback()
            cells = f.grid.copy()
            column = math.floor((1.45-ORIGIN[0])/RESOLUTION)
            cells[78:82, column] = 1
            f.offer(wait=False, metric=False, cells=cells)
        else:
            raise AssertionError(kind)

    def test_twelve_real_vetoes_before_and_between_registers_prevent_a_completed_drive_pair(self):
        kinds = ("gesture_pause", "terminal_stop", "front_ir", "new_owner",
                 "new_camera_generation", "localization_epoch", "feedback_epoch",
                 "wheel_vision_disagreement", "fresh_planner_hold", "new_near_target",
                 "new_raw_contact", "actual_feedback_stopping_sweep")
        for kind in kinds:
            for between in (False, True):
                with self.subTest(kind=kind, between=between):
                    f = self.fixture()
                    self.advance(f)
                    command_count = len(f.motor.commands)
                    register_count = len(f.motor.registers)
                    calls = []
                    def inject():
                        calls.append(kind)
                        self.apply_hazard(f, kind)
                    if between:
                        f.motor.between_registers = inject
                    else:
                        inject()
                    try:
                        f.ctl.tick()
                    except RuntimeError:
                        # A memory first-side write is observable; the second
                        # side must never be acknowledged after revocation.
                        self.assertTrue(between)
                    self.assertEqual(calls, [kind])
                    new = f.motor.commands[command_count:]
                    self.assertFalse(any(not command.stop for command in new))
                    writes = f.motor.registers[register_count:]
                    if between:
                        self.assertTrue(writes)
                        self.assertEqual(writes[0][0], "left")
                        self.assertEqual(len(writes), 1)
                    else:
                        self.assertEqual(f.motor.confirmed_pair, (0, 0))
                        self.assertTrue(new and new[-1].stop)

    def test_intermediate_contact_needs_new_clear_evidence_before_either_register_guard(self):
        for observed_clear in (False, True):
            for between in (False, True):
                with self.subTest(observed_clear=observed_clear, between=between):
                    f = self.fixture()
                    self.advance(f)
                    first = len(f.motor.commands)
                    register_count = len(f.motor.registers)
                    called = []
                    def observations_arrive():
                        called.append(True)
                        contact = f.grid.copy()
                        contact[78:82, 32:36] = 1
                        f.clock.now += .001
                        f.offer(wait=False, metric=False, cells=contact)
                        f.clock.now += .001
                        later = f.grid.copy() if observed_clear else np.full(GRID_SHAPE, -1, np.int8)
                        f.offer(wait=False, metric=False, cells=later)
                    if between:
                        f.motor.between_registers = observations_arrive
                    else:
                        observations_arrive()
                    try:
                        f.ctl.tick()
                    except RuntimeError:
                        self.assertTrue(between and not observed_clear)
                    self.assertEqual(called, [True])
                    commands = f.motor.commands[first:]
                    if observed_clear:
                        self.assertTrue(any(not command.stop for command in commands))
                        self.assertGreater(min(f.motor.confirmed_pair), 0)
                        self.assertEqual([side for side, _, _ in f.motor.registers[register_count:]],
                                         ["left", "right"])
                    else:
                        self.assertFalse(any(not command.stop for command in commands))
                        if between:
                            self.assertEqual(len(f.motor.registers[register_count:]), 1)
                        else:
                            self.assertEqual(f.motor.confirmed_pair, (0, 0))

    def test_two_metre_contact_survives_holes_until_actual_travel_reaches_its_stopping_sweep(self):
        f = self.fixture()
        self.advance(f, distance=3.)
        f.nav.step()  # Real planner selects its full first straight segment.
        route=f.nav.route
        self.assertEqual(route.plan.action,"straight")
        self.assertGreaterEqual(route.plan.distance_m,1.1)
        f.ctl.tick()
        contact=f.grid.copy()
        column=math.floor((2.-ORIGIN[0])/RESOLUTION)
        contact[78:82,column]=1
        self.advance(f,metric=False,cells=contact)
        contact_exposure=f.clock()
        f.ctl.tick()
        self.assertGreater(min(f.motor.confirmed_pair),0)
        original=(route.plan.map_stamp,route.plan.target_stamp,route.plan.valid_until)
        unknown=np.full(GRID_SHAPE,-1,np.int8)
        observed_motion=False
        for _ in range(90):
            self.advance(f,metric=False,cells=unknown)
            f.ctl.tick()
            observed_motion |= max(f.ctl.history[-1][1:3])>10
            if f.motor.confirmed_pair==(0,0):
                break
        tick=next(fields for kind,fields in reversed(f.log.rows) if kind=="attue_tick")
        self.assertTrue(observed_motion)
        self.assertEqual(f.motor.confirmed_pair,(0,0))
        self.assertEqual(tick["reason"],"measured_contact")
        self.assertGreater(f.clock()-contact_exposure,.7)
        self.assertTrue(any(source.measured_at==contact_exposure for source in f.frontend.contacts.sources))
        self.assertEqual((route.plan.map_stamp,route.plan.target_stamp,route.plan.valid_until),original)
        self.assertTrue(f.motor.commands[-1].stop)

    def test_new_depth_geometry_change_cannot_be_applied_in_the_old_action_frame(self):
        for between in (False, True):
            with self.subTest(between=between):
                f = self.fixture()
                self.advance(f)
                called = []
                def change_geometry():
                    called.append(True)
                    packet = f.frontend.peek_ready()[0]
                    # A prepared map geometry, not an image-pixel translation.
                    bad = PreparedGrid(packet, origin=(ORIGIN[0]+.20, ORIGIN[1]))
                    with f.frontend.lock:
                        f.frontend.current_control = bad
                first = len(f.motor.commands)
                if between:
                    f.motor.between_registers = change_geometry
                else:
                    change_geometry()
                try:
                    f.ctl.tick()
                except RuntimeError:
                    self.assertTrue(between)
                self.assertEqual(called, [True])
                self.assertFalse(any(not x.stop for x in f.motor.commands[first:]))
