import math
import unittest

import numpy as np

from attue.vio_map_view import apply, extrinsics, global_axle, join_poses, local_frame, rigid


class VioMapTests(unittest.TestCase):
    def test_pure_axle_turn_with_camera_lever_arm(self):
        # Aligned IMU/base axes; IMU 1 m ahead of axle. A left 90-degree turn
        # displaces IMU from (1,0) to (0,1), while the axle stays at the origin.
        imu_from_axle=rigid(np.eye(3),[-1,0,0])
        first=global_axle([1.,0,0],[0,0,0,1],imu_from_axle)
        last=global_axle([0.,1.,0],[0,0,math.sqrt(.5),math.sqrt(.5)],imu_from_axle)
        np.testing.assert_allclose(first,np.eye(4))
        np.testing.assert_allclose(last[:3,3],[0,0,0],atol=1e-12)
        np.testing.assert_allclose(apply(local_frame(first)@last,[2,0,.7]),[0,2,.7],atol=1e-12)

    def test_factory_translation_and_optical_axes(self):
        mount={"camera_x_m":1.,"camera_y_m":0,"camera_height_m":.8,
               "pitch_down_deg":0,"roll_indicator_deg":0}
        # IMU .2 m optical-forward of camera -> 1.2 m axle-forward.
        imu_from_axle=extrinsics(mount,rigid(np.eye(3),[0,0,.2]))
        base_from_imu=np.linalg.inv(imu_from_axle)
        np.testing.assert_allclose(base_from_imu[:3,3],[1.2,0,.8])
        np.testing.assert_allclose(apply(base_from_imu,[1,0,0]),[1.2,-1,.8])

    def test_no_interpolation_across_missing_or_invalid_states(self):
        rows=[]; gray=[]
        for cap in range(1,8):
            nanoseconds=cap*100000000
            gray.append(dict(capture_frame_id=cap,camera_generation=1,color_device_us=nanoseconds//1000,
                             pair_monotonic_s=cap*.1))
            if cap!=3:
                rows.append(dict(color_device_ns=nanoseconds,px_m=cap,py_m=0,pz_m=0,JPL_q_GtoI_x=0,
                                 JPL_q_GtoI_y=0,JPL_q_GtoI_z=0,JPL_q_GtoI_w=0 if cap==5 else 1))
        grouped,discarded=join_poses(rows,dict(image_caps=list(range(1,8)),camera_generation=1),gray,np.eye(4))
        self.assertEqual([[r[0] for r in g] for g in grouped],[[1,2],[4],[6,7]])
        self.assertEqual(len(discarded),1)


if __name__=="__main__":
    unittest.main()
