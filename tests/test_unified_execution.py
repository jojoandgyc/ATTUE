import math
import unittest
from dataclasses import replace

from attue.planner import Pose, Segment
from attue.unified_execution import GlobalRoute, RouteFollower, route_join, route_remainder


class Axle:
    circumference_m = .6
    max_rpm = 60.

    def motion(self, left, right):
        return (left + right)*.005, (right-left)*.03

    def wheels(self, speed, yaw_rate):
        return round(speed*100-yaw_rate/.06), round(speed*100+yaw_rate/.06)


class UnifiedExecutionTest(unittest.TestCase):
    def setUp(self):
        self.follower = RouteFollower(Axle(), max_rpm=24, accel_rpm_s=100, brake_rpm_s=100)
        self.route = GlobalRoute('s', (1, 2), 1, 8, Pose(0., 0., 0.),
                                 (Segment(1.5, 0.),), 14.)
        self.now = 10.
        self.measured = (0, 0)

    def tick(self, route, x=0., y=0., yaw=0., **kwargs):
        cmd = self.follower.tick(route, session_id='s', epoch=kwargs.get('epoch', (1, 2)),
                                 pose=Pose(x, y, yaw), measured_pair=self.measured, now=self.now)
        self.measured = cmd.left_rpm, cmd.right_rpm
        self.now += .05
        return cmd

    def test_slow_map_and_midroute_replacement_do_not_insert_zero(self):
        a = self.tick(self.route)
        b = self.tick(None, .02)
        c = self.tick(replace(self.route, revision=2, start=Pose(.04, 0., 0.)), .12)
        d = self.tick(self.route, .13)
        self.assertEqual([x.revision for x in (a,b,c,d)], [1,1,2,2])
        self.assertGreater(c.segment_fraction, .04)
        speeds = [x.left_rpm for x in (a, b, c, d)]
        self.assertTrue(all(s > 0 for s in speeds))
        self.assertEqual(speeds, sorted(speeds))

    def test_current_evidence_keeps_measured_remainder_through_a_slow_global_handoff(self):
        a = replace(self.route, valid_until=10.45)
        unreachable = replace(a, revision=2, start=Pose(.5, 1., 0.), valid_until=11.3)
        b = replace(a, revision=3, start=Pose(.12, 0., 0.), valid_until=11.3)
        cmds = []
        # The global planner only extends A after actual, compatible evidence.
        for step in range(20):
            now = 10.+step*.05
            offer = a if step < 5 else unreachable if step < 15 else b
            deadline = lambda route: 11.3 if route is a and step >= 4 else route.valid_until
            command = self.follower.tick(offer, session_id='s', epoch=(1, 2),
                                         pose=Pose(step*.009, 0., 0.), measured_pair=self.measured,
                                         now=now, execution_deadline=deadline)
            self.assertTrue(command.permits_write(offer, now))
            self.measured = command.left_rpm, command.right_rpm
            cmds.append(command)
        self.assertEqual([command.revision for command in cmds], [1]*15+[3]*5)
        self.assertGreater(min(command.left_rpm for command in cmds), 0)
        self.assertEqual(cmds[14].valid_until, 11.3)
        self.assertGreater(cmds[15].segment_fraction, 0.)
        self.now = 11.3
        self.assertEqual(self.tick(b, x=.2).reason, "route_expired")

    def test_budget_uses_measured_join_and_larger_acknowledged_braking_sweep(self):
        legs = (Segment(.4, 0.), Segment(.4, .4), Segment(0., .6), Segment(0., .2), Segment(-1., 0.))
        route = replace(self.route, segments=legs)
        self.tick(route, x=.3)
        budget = self.follower.execution_budget((10., 10.), (20., 20.))
        self.assertAlmostEqual(budget.remaining_m, .5)
        self.assertAlmostEqual(budget.remaining_rad, .4)
        self.assertAlmostEqual(budget.braking_m, .2*(.26+.10))
        self.assertAlmostEqual(budget.seconds_to_brake, (.5-budget.braking_m)/.2)
        # A pivot's budget uses actual yaw and excludes the following reverse.
        pivot = replace(route, revision=2, start=Pose(0., 0., 0.), segments=legs[2:])
        self.measured = (0., 0.)
        self.follower.sync_acknowledged_pair((0., 0.))
        self.tick(pivot, yaw=.2)
        budget = self.follower.execution_budget((-6., 6.), (-4., 4.))
        self.assertAlmostEqual(budget.remaining_m, 0.)
        self.assertAlmostEqual(budget.remaining_rad, .6)
        self.assertAlmostEqual(budget.braking_rad, .36*(.26+.03))
        self.assertAlmostEqual(budget.seconds_to_brake, (.6-budget.braking_rad)/.36)

    def test_forward_arc_with_reversing_inner_wheel_ends_previous_braking_budget(self):
        route = replace(self.route, segments=(Segment(.5, 0.), Segment(.1, 1.)))
        self.tick(route, x=.35)
        budget = self.follower.execution_budget((18, 18), (18, 18))
        self.assertAlmostEqual(budget.remaining_m, .15)
        self.assertEqual(budget.remaining_rad, 0.)

    def test_expired_candidate_keeps_path_until_valid_replacement_or_evidence_exhaustion(self):
        route = replace(self.route, valid_until=10.7)
        self.assertGreater(self.tick(route).left_rpm, 0)
        too_late = replace(route, revision=2, valid_until=10.01)
        pending = self.tick(too_late, x=.01)
        self.assertGreater(pending.left_rpm, 0)
        self.assertEqual(pending.revision, route.revision)
        replacement = replace(route, revision=3, valid_until=11.)
        joined = self.tick(replacement, x=.02)
        self.assertGreaterEqual(joined.left_rpm, pending.left_rpm)
        self.assertEqual(joined.revision, replacement.revision)
        self.now = 11.
        self.assertEqual(self.tick(None).reason, "route_expired")
        self.assertIs(self.follower.route, replacement)

    def test_out_of_order_before_obstacle_or_epoch_cannot_restore_route(self):
        cmd = self.tick(self.route)
        cut = replace(self.route, segments=(), revision=2, map_revision=9,
                      restriction_revision=2, reason="path_obstructed")
        self.assertFalse(cmd.permits_write(cut, self.now))
        self.assertEqual(self.tick(cut).reason, "path_obstructed")
        stale = replace(self.route, revision=3)
        self.assertEqual(self.tick(stale).reason, "path_obstructed")
        fresh = replace(self.route, revision=4, map_revision=10, restriction_revision=2)
        self.assertFalse(cmd.permits_write(fresh, self.now))
        self.assertGreater(self.tick(fresh).left_rpm, 0)
        self.assertEqual(self.tick(fresh, epoch=(1,3)).left_rpm, 0)
        self.assertGreater(self.tick(replace(self.route, epoch=(1,3)), epoch=(1,3)).left_rpm, 0)

    def test_pose_joins_arc_and_across_waypoints(self):
        bend = Segment(.5, math.pi/2)
        route = replace(self.route, segments=(Segment(.5, 0.),bend,Segment(.5, 0.)))
        pose = bend.advance(Pose(.5, 0., 0.), .35)
        i, fraction = route_join(route, pose)
        self.assertEqual(i, 1)
        self.assertAlmostEqual(fraction, .35)
        start, segments = route_remainder(route, pose)
        self.assertAlmostEqual(start.y, pose.y)
        self.assertAlmostEqual(segments[0].angle, .65*bend.angle)
        self.assertEqual(segments[1:], route.segments[2:])
        first = self.tick(route, .46)
        b = self.tick(route, .50)
        c = self.tick(route, pose.x, pose.y, pose.yaw)
        self.assertTrue(all(max(row.left_rpm,row.right_rpm)>0 for row in (first,b,c)))
        self.assertGreater(c.right_rpm,c.left_rpm)

    def test_stale_lease_and_explicit_pause_keep_current_revision_fenced(self):
        route = replace(self.route, valid_until=10.3)
        cmd = self.tick(route)
        self.assertTrue(cmd.permits_write(route, 10.299))
        self.assertFalse(cmd.permits_write(route, 10.3))
        self.follower.stop("paused")
        self.assertEqual(self.tick(route).reason, "paused")
        newer = replace(route,revision=2)
        self.assertGreater(self.tick(newer).left_rpm, 0)
        self.now=10.31
        self.assertEqual(self.tick(None).reason, "route_expired")
        self.assertEqual(self.tick(newer).left_rpm, 0)

    def test_only_measured_progress_finishes_and_reverse_matches_axle_direction(self):
        backward = replace(self.route, segments=(Segment(-.3, 0.),))
        for _ in range(12):
            self.assertLess(self.tick(backward).left_rpm, 0)
        cmd = self.tick(backward,-.3)
        self.assertEqual((cmd.left_rpm, cmd.right_rpm, cmd.reason), (0,0,"route_complete"))

    def test_exhausted_revision_cannot_restart_on_late_deadline_refresh(self):
        route = replace(self.route, valid_until=10.3)
        self.tick(route)
        self.now = 10.31
        self.assertEqual(self.tick(route).reason, "route_expired")
        def tick(candidate):
            return self.follower.tick(candidate, session_id='s', epoch=(1, 2), pose=route.start,
                                      measured_pair=(0, 0), now=self.now, execution_deadline=lambda r: 11.)
        self.assertEqual(tick(route).reason, "route_expired")
        self.assertGreater(tick(replace(route, revision=2)).left_rpm, 0)

    def test_measured_yaw_selects_remainder_of_pivot_across_angle_wrap(self):
        yaw = math.pi-.3
        pivot = replace(self.route, start=Pose(0,0,yaw), segments=(Segment(0,1.),))
        self.assertAlmostEqual(route_join(pivot,Pose(0,0,-math.pi+.1))[1], .4)
        cmd = self.tick(pivot, yaw=yaw)
        self.assertLess(cmd.left_rpm, 0)
        self.assertGreater(cmd.right_rpm, 0)
        done = self.tick(pivot, yaw=-math.pi+.7)
        self.assertEqual(done.reason, 'route_complete')

    def test_unreachable_replacement_preserves_active_route_unless_restricted(self):
        self.tick(self.route)
        drift = replace(self.route, revision=2, start=Pose(.5,1.,0.))
        self.assertIsNone(route_join(drift, Pose(0.,0.,0.)))
        self.assertEqual(self.tick(drift).revision, 1)
        cut = replace(drift, map_revision=9, revision=3, restriction_revision=3)
        self.assertEqual(self.tick(cut).reason,'route_restricted')

    def test_pending_unreachable_route_can_join_at_a_later_measured_pose(self):
        self.tick(self.route)
        next_route = replace(self.route,revision=2,start=Pose(.2,0.,0.))
        self.assertEqual(self.tick(next_route).revision,1)
        cmd = self.tick(None,x=.16)
        self.assertEqual(cmd.revision,2)
        self.assertGreater(cmd.left_rpm,0)

    def test_late_orderly_hold_preserves_earlier_still_joinable_candidate(self):
        self.tick(self.route)
        candidate = replace(self.route, revision=2, start=Pose(.2, 0., 0.))
        self.assertEqual(self.tick(candidate).revision, 1)
        expired_hold = replace(self.route, revision=3, valid_until=10.01,
                               segments=(), reason="following_distance")
        joined = self.tick(expired_hold, x=.16)
        self.assertEqual(joined.revision, 2)
        self.assertGreater(joined.left_rpm, 0)
        hard_stop = replace(expired_hold, revision=4, restriction_revision=4,
                            reason="near_route_obstructed")
        stopped = self.tick(hard_stop, x=.16)
        self.assertEqual((stopped.left_rpm, stopped.right_rpm, stopped.reason),
                         (0, 0, "near_route_obstructed"))

    def test_ack_baseline_does_not_accumulate_unsent_acceleration(self):
        for i in range(8):
            self.measured = (0, 0)
            cmd = self.tick(self.route)
            self.assertEqual((cmd.left_rpm,cmd.right_rpm),(5,5))
            self.follower.sync_acknowledged_pair((0,0))

    def test_join_and_tracking_use_entire_measured_body(self):
        self.assertIsNone(route_join(self.route,Pose(.4,0.,.10)))
        self.assertIsNotNone(route_join(self.route,Pose(.4,.03,.03)))
        narrow = replace(self.route,clearance_m=.03)
        self.assertIsNone(route_join(narrow,Pose(.4,.02,.03)))
        self.assertTrue(self.tick(narrow).left_rpm)
        self.assertEqual(self.tick(narrow,.2,yaw=.03).reason, "route_departure")

    def test_moving_wheel_does_not_instantly_invert_on_reverse_replacement(self):
        for _ in range(5):
            self.tick(self.route)
        back = replace(self.route,revision=2,segments=(Segment(-1.,0.),))
        samples = []
        for _ in range(8):
            cmd = self.tick(back)
            samples.append(cmd.left_rpm)
            if cmd.left_rpm:
                self.assertEqual(cmd.revision, self.route.revision if cmd.left_rpm > 0 else back.revision)
        self.assertGreater(samples[0],0)
        self.assertIn(0,samples)
        self.assertLess(samples[-1],0)

    def test_quantized_lagged_wheels_track_pivot_and_reverse_in_tight_route(self):
        for legs in ((Segment(.48,0.),Segment(0.,1.1),Segment(.48,0.)),
                     (Segment(-.4,-.5),Segment(.1,0.))):
            for time_constant in (0.,.15,.3):
                with self.subTest(legs=legs, lag=time_constant):
                    model = Axle()
                    follower = RouteFollower(model,max_rpm=24,accel_rpm_s=100,brake_rpm_s=100)
                    route = replace(self.route,segments=legs,valid_until=30.,clearance_m=.03)
                    pose, wheels = route.start, (0.,0.)
                    for tick in range(500):
                        cmd = follower.tick(route,session_id='s',epoch=(1,2),pose=pose,
                                            measured_pair=wheels,now=tick*.05)
                        if cmd.reason == "route_complete":
                            break
                        self.assertIn(cmd.reason, ("tracking","wheel_transition"))
                        gain = min(1., .05/max(1e-9,time_constant))
                        wheels = tuple(q+gain*(w-q) for q,w in zip(wheels,(cmd.left_rpm,cmd.right_rpm)))
                        v,w = model.motion(*wheels)
                        pose = Segment(.05*v,.05*w).advance(pose)
                    self.assertEqual(cmd.reason, "route_complete")

    def test_arrival_slows_and_explicit_hold_emits_zero(self):
        for _ in range(6):
            self.tick(self.route)
        initial = self.measured[0]
        speeds = [self.tick(self.route, x).left_rpm for x in (1.43,1.45,1.47,1.483)]
        self.assertEqual(speeds,sorted(speeds,reverse=True))
        self.assertLess(speeds[-1],initial)
        stop = self.tick(replace(self.route,segments=(),revision=2,reason="following_distance"))
        self.assertEqual((stop.left_rpm,stop.right_rpm,stop.reason),(0,0,'following_distance'))

    def test_distance_hold_ramps_on_existing_path_and_never_extends_lease(self):
        for _ in range(5):
            before = self.tick(self.route)
        hold = replace(self.route, segments=(), revision=2, reason="following_distance")
        self.assertTrue(before.permits_write(hold, self.now))
        self.assertFalse(replace(before, revision=2).permits_write(hold, self.now))
        self.assertFalse(before.permits_write(replace(hold, restriction_revision=2), self.now))
        rolling = self.tick(hold, x=.04)
        self.assertEqual(rolling.revision, self.route.revision)
        self.assertEqual(rolling.reason, "following_distance_braking")
        self.assertTrue(0 < rolling.left_rpm < before.left_rpm)
        self.now = self.route.valid_until
        stopped = self.tick(hold, x=.08)
        self.assertEqual((stopped.left_rpm, stopped.right_rpm, stopped.reason), (0, 0, "route_expired"))
        self.assertEqual(self.tick(hold, x=.08).reason, "following_distance")


if __name__ == '__main__':
    unittest.main()
