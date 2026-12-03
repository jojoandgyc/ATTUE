import unittest

import cv2
import numpy as np

from attue.visual_odometry import background, camera_parameters, estimate_step, static_tracks


class OdometryGeometry(unittest.TestCase):
    def setUp(self):
        self.shape = (360, 640)
        self.d = np.array([0.03, -0.025, 0.0012, 0.002, 0.011, -0.004, 0.009, 0.002])
        self.k = np.array([[375., 0., 320.], [0., 380., 180.], [0., 0., 1.]])

    def test_stationary_world_camera_turns_right_and_translates(self):
        rng = np.random.default_rng(81)
        xyz = rng.uniform([-1.5, -0.8, 2.2], [1.5, 0.8, 4.5], (220, 3))
        current = np.array([0.023, -0.006, 0.08])
        right = np.radians(7)
        c, s = np.cos(right), np.sin(right)
        camera_in_reference = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        in_next = (xyz - current) @ camera_in_reference
        def project(points):
            return cv2.projectPoints(points, np.zeros(3), np.zeros(3), self.k, self.d)[0][:, 0]
        uv2 = project(in_next)
        uv2[::7] += [20., 31.]  # Simultaneous gross correspondence errors.
        result = estimate_step(project(xyz), uv2, xyz[:, 2], self.k, self.d, self.shape)
        self.assertEqual(result["status"], "estimated")
        self.assertAlmostEqual(result["camera_heading_right_deg"], 7., places=3)
        np.testing.assert_allclose(result["next_center_in_reference_m"], current, atol=1e-4)
        np.testing.assert_allclose(result["R_reference_from_next"], camera_in_reference, atol=1e-4)

    def test_half_resolution_k6_preserves_distortion_and_sampling_origin(self):
        dist = dict(zip(("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"), self.d))
        dist.update(model="OBCameraDistortionModel.BROWN_CONRADY_K6", model_id=4)
        metadata = dict(rgbd_calibration=dict(calibration_valid=True, orientation_deg=0,
                        color_intrinsics=dict(width=1280, height=720, fx=750., fy=760., cx=640., cy=360.),
                        color_distortion=dist))
        k, d = camera_parameters(metadata, self.shape)
        np.testing.assert_equal(k, self.k)
        np.testing.assert_equal(d, self.d)

    def test_no_estimate_from_collinear_or_insufficient_support(self):
        x = np.linspace(100., 500., 40)
        uv = np.column_stack((x, x / 4 + 30))
        for p in (uv, uv[:8]):
            result = estimate_step(p, p.copy(), np.full(len(p), 2.), self.k, self.d, self.shape)
            self.assertNotEqual(result["status"], "estimated")

    def test_target_regions_and_missing_depth_produce_no_tracks(self):
        mask = background(self.shape, ([3.0], [[[0.4, 0.3, 0.6, 0.7]]]), 3.04)
        self.assertEqual(mask[170, 318], 0)
        self.assertEqual(mask[40, 80], 255)
        self.assertIsNone(background(self.shape, ([3.0], [[]]), 3.5))
        gray = np.zeros(self.shape, np.uint8)
        for y in range(125, 235, 20):
            for x in range(280, 365, 20):
                gray[y:y+5, x:x+5] = 255
        depth = np.full((720, 1280), 2000, np.uint16)
        self.assertEqual(len(static_tracks(gray, gray, depth, mask, mask)[2]), 0)
        gray[40:50, 80:90] = 255
        depth[:] = 0
        self.assertEqual(len(static_tracks(gray, gray, depth, mask, mask)[2]), 0)


if __name__ == "__main__":
    unittest.main()
