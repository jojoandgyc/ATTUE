"""Camera-path batching must preserve route choices and per-decision scoring."""
from dataclasses import asdict
import unittest

import numpy as np

from attue.live_planner import LivePlanner


class PlannerDeliveryTest(unittest.TestCase):
    def plan(self, model, position):
        grid = np.zeros((160, 150), np.int8)
        return model.plan(grid, np.zeros_like(grid, bool), origin=(-2., -4.), resolution=.05,
                          pose_odom=(0., 0., 0.), cap=1, epoch=(1, 1), map_stamp=10.,
                          target_id=(1, 1, 1), target_stamp=10., target_odom=position, now=10.1)

    def test_mixed_mounts_do_not_reuse_another_camera_endpoint_cache(self):
        # The same target/axle geometry lies on different camera-relative follow rings.
        cases = [
            ((.7, .15), (2.1, .15), "hold", 0., 0.),
            ((1., 0.), (2.1, .15), "reverse", -.3, 0.),
            ((1.2, -.24), (3., 1.6), "arc_left", .8914285714285715, .4902857142857143),
            ((0., 0.), (3., 1.6), "arc_left", 1.2, .66),
            ((.7, .15), (4.2, -1.), "arc_right", 1.2, -.66),
        ]
        for camera, target, action, distance, angle in cases + list(reversed(cases)):
            with self.subTest(camera=camera, target=target):
                result = self.plan(LivePlanner(camera_xy=camera), target)
                self.assertEqual(result.action, action)
                self.assertAlmostEqual(result.distance_m, distance)
                self.assertAlmostEqual(result.angle_rad, angle)
                self.assertEqual(result.valid_until, 10.25)
                self.assertEqual(result.target_stamp, 10.)

    def test_scoring_and_hysteresis_cannot_mutate_shared_next_decision_arrays(self):
        model = LivePlanner(camera_xy=(.7, .15))
        first = self.plan(model, (4.2, -1.))
        reference = asdict(first)
        # Repeated continuing-route discounts must not persist in the next plan's base costs.
        for _ in range(30):
            self.assertEqual(asdict(self.plan(model, (4.2, -1.))), reference)
        other = LivePlanner(camera_xy=(.7, .15))
        self.assertEqual(asdict(self.plan(other, (4.2, -1.))), reference)
        self.assertEqual(self.plan(model, (2.1, .15)).action, "hold")
        self.assertEqual(asdict(self.plan(other, (4.2, -1.))), reference)


if __name__ == "__main__":
    unittest.main()
