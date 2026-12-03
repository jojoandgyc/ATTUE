import unittest
from dataclasses import replace
from unittest.mock import patch

from attue.latest_raw import PreparedGrid
import test_live_body_follow as body
import test_loss_search as loss


class BodyModeHandoffTest(unittest.TestCase):
    def setUp(self):
        self.sim = body.BodyFollowExecutionTest()
        self.sim.setUp()

    def test_recovered_wheel_disagreement_releases_only_new_body_evidence(self):
        sim = self.sim
        nav = sim.nav
        nav._produce_body_follow()
        old = nav._body_candidate
        fault = "wheel_vision_disagreement"
        nav._record_wheel_fault(fault, "visual_delta", 10.11)
        self.assertEqual(nav.active_route_interlock(old), fault)
        sim.clock.now = 10.20
        sim.person = replace(sim.person, exposure_s=10.15, published_s=10.18, cap=102)
        sim.ready = PreparedGrid(replace(sim.ready.packet, color_exposure_s=10.1499, depth_exposure_s=10.15, cap=102))
        sample = (10.18, 0., 0., True)
        nav.control_wheels.append(sample)
        sim.ctl.history.append(sample)
        nav._produce_body_follow()
        self.assertIs(nav._body_candidate, old)
        nav._recover_wheels(fault, 10.18)
        nav._produce_body_follow()
        self.assertEqual(nav.active_route_interlock(old), fault)
        self.assertEqual(nav._execution_block, fault)  # Odometry is still rebuilding.
        self.assertIsNone(nav.active_route_interlock(nav._body_candidate))
        sim.ctl.tick()
        self.assertTrue(all(value > 0 for _, value in sim.motor.registers))
        self.assertEqual(len(sim.motor.registers), 2)
        sim.hazard = "gesture_paused"
        self.assertEqual(nav.active_route_interlock(nav._body_candidate), sim.hazard)

    def test_real_loss_turn_and_same_owner_return_while_odometry_restarts(self):
        sim = self.sim
        sensed = loss.LossSearchTest()
        sensed.setUp()
        sim.nav.hub = sensed.hub
        sensed.detector(9.91, .8)
        episode = sensed.detector(10.06)
        self.assertTrue(episode.observed)
        sim.nav._execution_block = "localization_restarting"
        sim.nav.control_wheels.appendleft((9.8, 0., 0., True))
        sim.ctl.history.appendleft((9.8, 0., 0., True))
        sim.nav._produce_body_follow()
        search_route = sim.nav._body_candidate
        self.assertEqual(search_route.plan.action, "search_right")
        self.assertEqual(search_route.plan.search_anchor, episode.anchor)
        odom_follow = replace(search_route, plan=replace(search_route.plan, frame_id="odom", search_anchor=None,
                                                        target_stamp=episode.anchor_s, authority_stamp=None))
        self.assertEqual(sim.nav.body_execution_read(sim.clock(), odom_follow), (search_route, None))
        newer_follow = replace(odom_follow, plan=replace(odom_follow.plan, target_stamp=episode.loss_s+.01))
        self.assertIsNone(sim.nav.body_execution_read(sim.clock(), newer_follow))
        sim.ctl.tick()
        self.assertIs(sim.ctl.execution.route, search_route)
        self.assertEqual([v > 0 for _, v in sim.motor.registers], [True, False])

        sensed.detector(10.19, .62)
        sim.clock.now = 10.24
        sim.person = replace(sim.person, identity=episode.identity, exposure_s=10.19,
                             published_s=10.22, cap=sensed.cap)
        sim.ready = PreparedGrid(replace(sim.ready.packet, color_exposure_s=10.1999, depth_exposure_s=10.20, cap=103))
        sample = (10.21, 0., 0., True)
        sim.nav.control_wheels.append(sample)
        sim.ctl.history.append(sample)
        sim.nav._produce_body_follow()
        follow = sim.nav._body_candidate
        self.assertIsNone(follow.plan.search_anchor)
        self.assertEqual(sim.nav.active_route_interlock(search_route), "loss_search_ended")
        self.assertEqual(sim.nav.body_execution_read(sim.clock(), search_route), (follow, None))
        old_odom_scan = replace(search_route, plan=replace(search_route.plan, frame_id="odom"))
        self.assertEqual(sim.nav.body_execution_read(sim.clock(), old_odom_scan), (follow, None))
        other_owner = replace(old_odom_scan, plan=replace(old_odom_scan.plan, target_id=(2, 2, 2)))
        self.assertIsNone(sim.nav.body_execution_read(sim.clock(), other_owner))
        sim.ctl.tick()
        self.assertIs(sim.ctl.execution.route, follow)
        self.assertGreater(min(sim.ctl.last_pair), 0)

    def late_map_proposal(self):
        sim = self.sim
        sim.clock.now = 10.32
        sim.person = replace(sim.person, exposure_s=10.26, published_s=10.31)
        for stamp in (10.19, 10.30):
            sample = (stamp, 0., 0., True)
            sim.nav.control_wheels.append(sample)
            sim.ctl.history.append(sample)
        sim.nav._produce_body_follow()
        self.assertIsNone(sim.nav._body_candidate)
        route = sim.nav._body_depth_proposal
        self.assertIsNotNone(route)
        self.assertTrue(route.observation.needs_new_depth)
        self.assertEqual(route.plan.map_stamp, sim.ready.packet.depth_exposure_s)
        self.assertIsNone(sim.nav.body_execution_read(sim.clock(), None))
        return route

    def test_centered_loss_keeps_the_first_feasible_side_on_the_next_map(self):
        sim = self.sim
        sensed = loss.LossSearchTest()
        sensed.setUp()
        sim.nav.hub = sensed.hub
        sensed.detector(9.91, .50)
        episode = sensed.detector(10.06)
        self.assertEqual(episode.direction, 0)
        sim.nav.control_wheels.appendleft((9.8, 0., 0., True))
        packet = sim.ready.packet
        free, _, dynamic, _ = packet.prepared_layers
        blocked = free.copy()
        blocked[88, 31] = 1
        blocked.setflags(write=False)
        sim.ready = PreparedGrid(replace(packet, prepared_layers=(blocked, blocked, dynamic, None)))
        sim.nav._produce_body_follow()
        self.assertEqual(sim.nav._body_candidate.plan.action, "search_right")
        sim.ready = PreparedGrid(replace(packet, cap=101, color_exposure_s=10.09, depth_exposure_s=10.0901))
        sim.nav._produce_body_follow()
        self.assertEqual((sim.nav._body_candidate.plan.cap, sim.nav._body_candidate.plan.action),
                         (101, "search_right"))

    def test_late_map_can_prepare_before_next_depth_and_use_its_real_obstacle_result(self):
        for wall in (False, True):
            with self.subTest(wall=wall):
                self.setUp()
                sim = self.sim
                route = self.late_map_proposal()
                next_frame = body.BodyFollowTest.ready(wall=wall).packet
                sim.ready = PreparedGrid(replace(next_frame, cap=104, color_exposure_s=10.31,
                                                 depth_exposure_s=10.3101))
                sim.clock.now = 10.35
                self.assertEqual(sim.nav.body_execution_read(sim.clock(), None), (route, None))
                sim.ctl.tick()
                moving = [v for _, v in sim.motor.registers if v > 0]
                self.assertEqual(len(moving), 0 if wall else 2)

    def test_unobserved_and_expired_new_depth_cannot_release_proposal(self):
        sim = self.sim
        route = self.late_map_proposal()
        packet = body.BodyFollowTest.ready(outage=True).packet
        sim.ready = PreparedGrid(replace(packet, cap=104, color_exposure_s=10.31, depth_exposure_s=10.3101))
        self.assertIsNone(sim.nav.body_execution_read(sim.clock(), None))
        sim.ready = PreparedGrid(replace(body.BodyFollowTest.ready().packet, cap=105,
                                         color_exposure_s=10.32, depth_exposure_s=10.3201))
        sim.clock.now = route.plan.valid_until
        self.assertIsNone(sim.nav.body_execution_read(sim.clock(), None))

    def test_worker_reads_next_notification_after_one_failure(self):
        nav = self.sim.nav
        produce = nav._produce_body_follow
        calls = []

        def one_iteration():
            calls.append(None)
            if len(calls) == 1:
                nav._body_ready.set()
                raise ValueError("interrupted input")
            produce()
            nav.quit.set()

        nav._body_ready.set()
        with patch.object(nav, "_produce_body_follow", side_effect=one_iteration):
            nav._body_follow_loop()
        self.assertEqual(len(calls), 2)
        self.assertIsNotNone(nav._body_candidate)
