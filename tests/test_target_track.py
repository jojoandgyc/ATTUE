import math
import unittest

from attue.replay import Pose
from attue.target_track import Observation, TargetTrack


ORIGIN = Pose(0, 0, 0, 0)


class TargetTrackTests(unittest.TestCase):
    def test_moving_person_observed_from_turning_vehicle(self):
        tracker = TargetTrack("walker")
        for step in range(7):
            t = step * 0.1
            # Odom target moves (+0.6, -0.2) m/s. Robot translates as it turns.
            world = 2 + 0.6*t, 1 - 0.2*t
            pose = Pose(3, 0.7*t, -0.1*t, t*math.pi/2)
            dx, dy = world[0]-pose.x, world[1]-pose.y
            c, s = math.cos(pose.yaw), math.sin(pose.yaw)
            camera_point = c*dx + s*dy, -s*dx + c*dy
            state = tracker.update(t, pose, [Observation("walker", camera_point)])
            self.assertEqual((state.status, state.segment), ("observed", 3))
            self.assertAlmostEqual(state.position[0], world[0])
            self.assertAlmostEqual(state.position[1], world[1])
        self.assertAlmostEqual(state.velocity[0], 0.6)
        self.assertAlmostEqual(state.velocity[1], -0.2)

    def test_one_noisy_sample_leaves_robust_velocity(self):
        tracker = TargetTrack(7)
        for i in range(7):
            t = i / 10
            y = 0.1 if i == 3 else 0
            state = tracker.update(t, ORIGIN, [Observation(7, (1.0+t, y))])
            self.assertEqual(state.status, "observed")
        self.assertAlmostEqual(state.velocity[0], 1.0)
        self.assertAlmostEqual(state.velocity[1], 0.0)

    def test_occlusion_prediction_expires_from_last_measurement(self):
        tracker = TargetTrack("A", prediction_s=0.25)
        tracker.update(0, ORIGIN, [Observation("A", (1, 0))])
        tracker.update(0.1, ORIGIN, [Observation("A", (1.1, 0))])
        for t, candidates in ((0.2, [Observation("A", None)]), (0.3, None)):
            st = tracker.update(t, ORIGIN, candidates)
            self.assertEqual((st.status, st.last_observed_s), ("predicted", 0.1))
            self.assertAlmostEqual(st.position[0], 1+t)
        st = tracker.update(0.4, ORIGIN, [])
        self.assertEqual((st.status, st.position, st.velocity), ("expired", None, None))
        st = tracker.update(0.5, ORIGIN, [Observation("A", (2.0, 0))])
        self.assertEqual((st.status, st.velocity), ("observed", None))

    def test_invalid_depth_and_background_jump_never_advance_track(self):
        tracker = TargetTrack(1)
        tracker.update(0, ORIGIN, [Observation(1, (1, 0))])
        a = tracker.update(0.1, ORIGIN, [Observation(1, (float("nan"), 0))])
        b = tracker.update(0.2, ORIGIN, [Observation(1, (8.5, 0))])
        self.assertEqual((a.reason, b.reason), ("invalid_position", "position_jump"))
        self.assertEqual((b.status, b.position, b.velocity, b.last_observed_s),
                         ("predicted", (1, 0), None, 0))

    def test_ambiguous_or_unlabelled_targets_do_not_rebind(self):
        for detections in ([Observation(None, (1, 0)), Observation(None, (1.5, 0))],
                           [Observation("A", (1, 0)), Observation("A", (1.5, 0))],
                           [Observation("B", (1, 0))]):
            with self.subTest(detections=detections):
                tracker = TargetTrack("A")
                tracker.update(0, ORIGIN, [Observation("A", (1, 0))])
                st = tracker.update(.1, ORIGIN, detections)
                self.assertEqual((st.status, st.position, st.selected_id), ("identity_conflict", None, "A"))
                self.assertIsNone(tracker.update(.2, ORIGIN, []).position)
                st = tracker.update(.3, ORIGIN,
                                    [Observation("A", (1.05, 0)), Observation("B", (2, 0))])
                self.assertEqual((st.status, st.position, st.velocity), ("observed", (1.05, 0), None))

    def test_odom_segment_or_missing_pose_clears_old_coordinates(self):
        for interrupted_pose in (None, Pose(1, 0, 0, 0)):
            with self.subTest(interrupted_pose=interrupted_pose):
                tracker = TargetTrack("A")
                tracker.update(0, Pose(0, 8, 0, 0), [Observation("A", (1, 0))])
                st = tracker.update(.1, interrupted_pose, [Observation("A", (1, 0))])
                self.assertEqual((st.status, st.position), ("odom_reset", None))
                st = tracker.update(.2, Pose(1, 0, 0, 0), [Observation("A", (1, 0))])
                self.assertEqual((st.status, st.segment, st.position, st.velocity),
                                 ("observed", 1, (1, 0), None))

    def test_explicit_selection_resets_history_and_reordered_frames_rejected(self):
        tracker = TargetTrack(1)
        tracker.update(0, ORIGIN, [Observation(1, (1, 0))])
        with self.assertRaises(ValueError):
            tracker.update(0, ORIGIN, [Observation(1, (1, 0))])
        with self.assertRaises(ValueError):
            tracker.select(None)
        tracker.select(2)
        self.assertIsNone(tracker.update(.1, ORIGIN).position)
        st = tracker.update(.2, ORIGIN, [Observation(1, (.9, 0)), Observation(2, (3, 0))])
        self.assertEqual((st.selected_id, st.position, st.velocity), (2, (3, 0), None))


if __name__ == "__main__":
    unittest.main()
