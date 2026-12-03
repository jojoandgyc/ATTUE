import math
import unittest

from attue.follow_demo import DT, TRACK_WIDTH, execute_tick, run_case, trajectory
from attue.planner import Pose, Segment


class FollowDemoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.door = run_case()
        cls.unknown = run_case(True, seconds=3.)

    def test_wheel_execution_realizes_both_arc_and_pivot(self):
        actions = ["tight_left", "pivot_right", "straight"]
        original = trajectory(actions)
        target = Pose(.7, 1., .32)
        for segment in original:
            target = segment.advance(target)
        actual = Pose(.7, 1., .32)
        route = trajectory(actions)
        saw_spin = saw_arc = False
        for _ in range(1000):
            if not route:
                break
            left, right = execute_tick(route, .47)
            saw_spin |= left*right < 0
            saw_arc |= abs(left-right) > .01 and left*right > 0
            actual = Segment((left+right)*DT/2, (right-left)*DT/TRACK_WIDTH).advance(actual)
        self.assertFalse(route)
        self.assertTrue(saw_spin and saw_arc)
        for value, goal in zip((actual.x, actual.y, actual.yaw), (target.x, target.y, target.yaw)):
            self.assertAlmostEqual(value, goal)

    def test_robot_clears_door_and_accepts_moving_route_updates(self):
        summary = self.door["summary"]
        self.assertTrue(summary["rear_cleared_door"])
        self.assertEqual(summary["swept_contact_ticks"], 0)
        self.assertEqual(summary["replacement_stop_ticks"], 0)
        self.assertGreater(summary["moving_route_replacements"], 3)
        self.assertLess(abs(summary["final_follow_m"]-1.4), .12)
        self.assertLess(summary["mean_abs_follow_error_m"], .18)
        timeline = self.door["timeline"]
        self.assertEqual(len(timeline), 280)
        self.assertTrue(any(abs(row["left_m_s"]-row["right_m_s"]) > .05 for row in timeline))
        for row in timeline:
            self.assertAlmostEqual(row["follow_m"], math.dist(row["robot_end_xy_yaw"][:2],
                                                              row["target_truth_end_xy_m"]))

    def test_short_occlusion_coasts_then_expires_and_reacquires(self):
        rows = self.door["timeline"]
        self.assertTrue(any(6.8 <= r["time_s"] < 7.65 and r["target_state"]=="predicted" for r in rows))
        lost = [r for r in rows if r["state"]=="lost_target"]
        self.assertTrue(lost)
        for row in lost:
            self.assertEqual(row["target_state"], "expired")
            self.assertEqual((row["route_id"], row["left_m_s"], row["right_m_s"]), (None, 0., 0.))
        self.assertTrue(any(r["time_s"] > lost[-1]["time_s"] and r["state"]=="following" for r in rows))

    def test_unknown_opening_cannot_be_planned_through(self):
        self.assertFalse(self.unknown["summary"]["rear_cleared_door"])
        self.assertGreater(self.unknown["summary"]["state_seconds"]["no_known_route"], 1.)
        self.assertTrue(any(p["status"] != "found" for p in self.unknown["plans"]))
        for row in self.unknown["timeline"]:
            if row["state"] == "no_known_route":
                self.assertEqual((row["route_id"], row["left_m_s"], row["right_m_s"]), (None, 0., 0.))


if __name__ == "__main__":
    unittest.main()
