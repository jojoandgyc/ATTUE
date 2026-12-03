import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from attue.history_replay import ExposurePair, PoseLookup, recorded_inputs


class DepthExposureTests(unittest.TestCase):
    def setUp(self):
        self.anchors = [(1000000, 5, 10., 1, (0., 0., 0.)),
                        (1100000, 8, 10.1, 1, (4., 0., 0.))]
        self.wheels = np.array([[9.96, 9.959, 1.], [10.05, 10.048, 2.]])
        us = np.arange(980000, 1110001, 10000)
        self.gyro = np.column_stack((us, 9. + us*1e-6, np.zeros(len(us))))

    def lookup(self, wheels=None, gyro=None):
        return PoseLookup(self.anchors, self.wheels if wheels is None else wheels,
                          self.gyro if gyro is None else gyro)

    def test_recorded_pair_requires_epoch_source_device_cap_and_published_status(self):
        def capture(cap, epoch=1):
            return dict(event='capture', capture_id=cap, camera_timing=dict(
                capture_generation=epoch, color_device_us=cap*100000,
                source_monotonic=10.+cap, color_capture_monotonic=10.+cap+.0001))

        def pair(cap, **changes):
            return dict(dict(event='camera_registered_pair', status='published',
                             capture_generation=1, color_device_us=cap*100000,
                             source_monotonic=10.+cap, depth_device_us=cap*100000+155), **changes)

        entries = [pair(1), capture(1), pair(1), capture(2), pair(2, capture_generation=7),
                   capture(3), pair(3, color_device_us=899), capture(4), pair(4), pair(4, depth_device_us=420020),
                   capture(5), pair(5, source_monotonic=22.), capture(6), pair(6, capture_id=7),
                   capture(7), pair(7, status='pending'), capture(8), pair(8, depth_device_us=None)]
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run/'events.jsonl').write_text('\n'.join(map(json.dumps,entries)), encoding='utf-8')
            (run/'vio_recording').mkdir()
            with (run/'vio_recording/imu.csv').open('w', newline='', encoding='utf-8') as stream:
                csv.writer(stream).writerow(['kind','camera_generation','provider_generation','device_us',
                                             'arrival_monotonic_s','x','y','z'])
            pairs, wheels, gyro = recorded_inputs(run, dict(camera_generation=1, provider_generation=1), np.eye(3))
        self.assertEqual(set(pairs), {1})
        self.assertEqual((wheels.shape,gyro.shape), ((0,3),(0,3)))
        self.assertAlmostEqual(pairs[1].depth_host, 11.000255)

    def test_paired_later_depth_propagates_155_us_even_after_final_color_pose(self):
        k = self.lookup()
        e,p,s = k.at_depth(ExposurePair(10.1,10.1,1100000,1100155),10.1,8,'exact')
        self.assertEqual((e,s), (1,'vio_same_cap_depth_corrected'))
        np.testing.assert_allclose(p, (4.000310,0,0), atol=1e-12)
        # Existing callers requesting the original color exposure keep exact states.
        self.assertEqual(k.at(1100000,10.1,8,'exact'), (1,(4.,0.,0.),'vio_exact'))
        self.assertEqual(k.at_depth(ExposurePair(10.1,10.1,1100000,1100000),10.1,8,'exact'),
                         k.at(1100000,10.1,8,'exact'))

    def test_subframe_uses_past_vio_slope_when_latest_wheel_is_invalid(self):
        self.anchors[0] = (*self.anchors[0][:4], (0., -1., 3.14))
        self.anchors[1] = (*self.anchors[1][:4], (.1, -1., -3.14))
        self.wheels[-1, 2] = np.nan
        k = self.lookup()
        state = k.at_depth(ExposurePair(10.1,10.1,1100000,1100155),10.1,8,'exact')
        self.assertEqual(state[2], 'vio_same_cap_depth_vio_slope')
        expected_yaw = -3.14 + (2*np.pi-6.28)*.00155
        np.testing.assert_allclose(state[1], (.100155, -1., expected_yaw), atol=1e-12)
        self.anchors[1] = (*self.anchors[1][:3], 2, self.anchors[1][4])
        self.assertIsNone(self.lookup().at_depth(ExposurePair(10.1,10.1,1100000,1100155),10.1,8,'exact'))

    def test_negative_depth_skew_never_uses_its_future_color_pose(self):
        k = self.lookup()
        pair = ExposurePair(10.1,10.1,1100000,1099850)
        self.assertIsNone(k.at_depth(pair,10.1,8,'exact'))
        _,p,s = k.at_depth(pair,10.1,8,'propagate')
        self.assertEqual(s,'vio_plus_gyro_wheels')
        # The speed change at +50 ms can only affect the second interval.
        self.assertAlmostEqual(p[0], .05 + .04985*2, places=11)
        self.assertIsNone(k.at_depth(ExposurePair(10.,10.,1000000,999990),10.,5,'propagate'))

    def test_host_arrival_and_sensor_time_both_limit_gyro_and_wheels(self):
        wheels = np.array([[9.96,9.959,1.], [10.1,10.04,40.]])
        gyro = self.gyro.copy()
        # Delivered after this depth, despite its device stamp preceding exposure.
        gyro[gyro[:,0]==1000000,1:] = [10.1,500.]
        # Arrived early but measured after the queried depth.
        gyro[gyro[:,0]==1010000,1:] = [10.,500.]
        k = self.lookup(wheels,gyro)
        state = k.at_depth(ExposurePair(10.,10.,1000000,1000155),10.,5,'exact')
        np.testing.assert_allclose(state[1], (.000155,0.,0.),atol=1e-12)

    def test_missing_stale_invalid_and_interrupted_sensor_evidence(self):
        pair = ExposurePair(10.,10.,1000000,1000155)
        invalid = [self.lookup(wheels=np.array([[9.7,9.7,0.]])),
                   self.lookup(wheels=np.array([[10.02,10.01,0.]])),
                   self.lookup(wheels=np.array([[9.99,9.99,np.nan]])),
                   self.lookup(gyro=np.array([[970000,9.97,0.]])),
                   self.lookup(gyro=np.array([[1000000,10.,np.nan]]))]
        for k in invalid:
            self.assertIsNone(k.at_depth(pair,10.,5,'exact'))
        k=self.lookup(gyro=np.array([[990000,9.99,0.],[1023000,10.023,0.]]))
        self.assertIsNone(k.at(1024000,10.024,6,'propagate'))
        self.anchors[1] = (*self.anchors[1][:3], 2, self.anchors[1][4])
        self.assertIsNone(self.lookup().at(1024000,10.024,6,'propagate'))

    def test_wrong_cap_host_and_frame_skew_rejected(self):
        k = self.lookup()
        pair = ExposurePair(10.,10.,1000000,1000155)
        self.assertIsNone(k.at_depth(pair,10.000001,5,'propagate'))
        self.assertIsNone(k.at_depth(pair,10.,4,'propagate'))
        self.assertIsNone(k.at_depth(ExposurePair(10.,10.,1000010,1000165),10.,5,'propagate'))
        self.assertIsNone(k.at_depth(ExposurePair(10.1001,10.1001,1100100,1100000),10.1001,9,'propagate'))
        self.assertIsNone(k.at_depth(ExposurePair(10.,10.,1000000,1033000),10.,5,'propagate'))


if __name__ == '__main__':
    unittest.main()

