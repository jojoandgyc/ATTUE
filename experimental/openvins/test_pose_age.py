import unittest

from experimental.openvins.pose_age import imu_ready, tick_ages


class PoseAgeTests(unittest.TestCase):
    def test_interpolated_accelerometer_waits_for_upper_bracket_and_late_lower(self):
        raw={"gyro":([100,110],[1.0,1.1]),"accel":([95,105,115],[1.2,1.05,1.15])}
        self.assertEqual(imu_ready(100,raw),1.2)
        self.assertEqual(imu_ready(110,raw),1.15)
        with self.assertRaises(ValueError):
            imu_ready(116,raw)

    def test_control_reads_only_ready_initialized_measurements_and_holds_last(self):
        frames=[dict(initialized=0,estimated_pose_ready_s=.25,exposure_s=.1,cap=1),
                dict(initialized=1,estimated_pose_ready_s=.5,exposure_s=.4,cap=2),
                dict(initialized=1,estimated_pose_ready_s=.75,exposure_s=.6,cap=3)]
        rows=tick_ages([.3,.499,.5,.7,.75],frames)
        self.assertEqual([r["cap"] for r in rows],[None,None,2,2,3])
        self.assertAlmostEqual(rows[-1]["pose_age_ms"],150)

