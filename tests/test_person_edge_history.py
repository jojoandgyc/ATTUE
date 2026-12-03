"""Offline regression scenarios for ambiguous static history, at actual 3-D heights."""
import math
import unittest

import numpy as np

from attue.evidence_map import change_frame
from attue.perception import CameraGeometry
from attue.person_edge_history import PersonEdgeHistory


GEOM = CameraGeometry(100, 100, 80., 80., 50., 50., (0.,)*5)
MOUNT = dict(camera_x_m=0., camera_y_m=0., camera_height_m=.5, pitch_down_deg=0., roll_indicator_deg=0.)
POSE = (0., 0., 0.)
SLEEVE = (2.02, .015, .72)
LEG = (2.02, .015, .22)


class TestPersonEdgeHistory(unittest.TestCase):
    def setUp(self):
        self.history = PersonEdgeHistory(.05, .8, 12.)

    def sample(self, stamp, hits=(), pose=POSE, depth=None, history=None, epoch=1):
        local = change_frame(np.asarray(hits).reshape((-1, 3)), pose, inverse=True)
        return (self.history if history is None else history).update(
            stamp, epoch, pose, local, depth=depth, geom=GEOM, mount=MOUNT)

    def independent_views(self, hits):
        for t, y in ((0., 0.), (.2, .04), (.41, .10)):
            self.sample(t, hits, (0., y, 0.))

    def test_static_camera_or_rotating_about_optical_centre_does_not_confirm_sleeve(self):
        self.sample(0., [SLEEVE])
        for t, yaw in ((.2, 0.), (.41, 0.), (.61, math.radians(8))):
            self.assertEqual(len(self.sample(t, [SLEEVE], (0., 0., yaw))), 1)
        self.assertEqual(len(self.sample(1.42)), 0)

    def test_distinct_exposures_and_spatial_baseline_required(self):
        self.sample(0., [LEG])
        self.sample(.41, [LEG], (0., .10, 0.))
        self.sample(.41, [LEG], (0., .20, 0.))
        self.assertEqual(len(self.sample(1.22)), 0)

    def test_independent_views_promote_with_a_bounded_lifetime(self):
        self.sample(0., [LEG], epoch=2)
        self.sample(.2, [LEG], (0., .04, 0.), epoch=2)
        self.sample(.41, [LEG], (0., .10, 0.), epoch=2)
        self.assertEqual(len(self.sample(5., epoch=2)), 1)
        self.assertEqual(len(self.sample(12.42, epoch=2)), 0)

    def test_newer_clearance_only_removes_height_actually_seen_through(self):
        self.independent_views([SLEEVE, LEG])
        depth = np.zeros((100, 100), np.uint16)
        # The upper area sees the wall behind the sleeve. Below it the chair
        # leg is occluded or still present. Both share one top-down map cell.
        depth[:47] = 3200
        depth[47:] = 2000
        remaining = self.sample(2., depth=depth)
        np.testing.assert_allclose(remaining, [LEG])
        self.assertEqual(self.history.cleared_count, 1)

    def test_depth_holes_and_foreground_do_not_establish_free_space(self):
        self.independent_views([SLEEVE])
        depth = np.full((100, 100), 3200, np.uint16)
        # One missing witness, then closer foreground in front of the old point.
        depth[41, 49] = 0
        self.assertEqual(len(self.sample(2., depth=depth)), 1)
        depth.fill(1300)
        self.assertEqual(len(self.sample(3., depth=depth)), 1)
        depth.fill(3200)
        self.assertEqual(len(self.sample(4., depth=depth)), 0)

    def test_fork_discards_clearing_and_epoch_starts_clean(self):
        self.independent_views([SLEEVE])
        pending = self.history.fork()
        depth = np.full((100, 100), 3200, np.uint16)
        self.assertEqual(len(self.sample(1., depth=depth, history=pending)), 0)
        self.assertEqual(len(self.sample(2.)), 1)
        self.assertEqual(len(self.sample(.1, epoch=2)), 0)

    def test_crowded_exposure_preserves_all_current_hits_and_prior_confirmed_hit(self):
        self.independent_views([LEG])
        new = np.array([(2., .051*i, .72) for i in range(2050)])
        self.assertEqual(len(self.sample(.6, new)), len(new) + 1)
        np.testing.assert_allclose(self.sample(2.), [LEG])


if __name__ == '__main__':
    unittest.main()
