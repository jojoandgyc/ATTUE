import unittest

import numpy as np

from attue.angular_check import gyro_epochs, heading_deg, integrate, proper_rotation


class AngularCheck(unittest.TestCase):
    def test_fractional_endpoints_nonidentity_extrinsic_and_right_turn(self):
        # Gyro +X maps to color +Y (down). A positive rotation turns the optical axis right.
        color_from_gyro = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        times = np.array([1000, 11000, 21000, 31000])
        omega_x = np.array([0., 1., 2., 3.])
        gyro = np.column_stack((omega_x, np.zeros(4), np.zeros(4)))
        rotation, intervals = integrate(times, gyro, 6000, 26000, color_from_gyro)
        self.assertEqual(intervals, 3)
        self.assertAlmostEqual(heading_deg(rotation), np.rad2deg(.020 * 1.5), places=10)
        np.testing.assert_allclose(rotation[:, 1], [0., 1., 0.], atol=1e-12)

    def test_noncommuting_body_rate_is_right_multiplied(self):
        # Piecewise triangular pulses of exactly pi/2 first about body x, then body y.
        times = np.arange(5)*100000
        rates = np.zeros((5, 3))
        rates[1, 0] = rates[3, 1] = np.pi / .2
        rotation, _ = integrate(times, rates, 0, 400000, np.eye(3))
        expected = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
        np.testing.assert_allclose(rotation, expected, atol=1e-10)

    def test_gaps_resets_and_provider_changes_create_separate_epochs(self):
        rows = [dict(kind="gyro", device_us=t, camera_generation=1, provider_generation=p,
                     x=0, y=0, z=0) for t, p in [(10, 1), (20, 1), (51, 1), (5, 1), (8, 2)]]
        epochs = gyro_epochs(rows, 20)[1]
        self.assertEqual([t.tolist() for _, t, _ in epochs], [[10, 20], [51], [5], [8]])
        with self.assertRaises(ValueError):
            integrate(epochs[0][1], epochs[0][2], 10, 51, np.eye(3))

    def test_reflection_is_rejected(self):
        with self.assertRaises(ValueError):
            proper_rotation(np.diag([1., 1., -1.]))


if __name__ == "__main__":
    unittest.main()
