import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from attue.live_graph import LiveGraph, Observation, _Incremental, camera_pose

try:
    import cv2
    from experimental.slam import graph
except ImportError:
    graph=None


MOUNT=dict(camera_x_m=1.,camera_y_m=.1,camera_height_m=.92,pitch_down_deg=12.,roll_indicator_deg=0.)


def binding(w,h):
    intr=dict(width=w,height=h,fx=.85*w,fy=.85*w,cx=w/2-.5,cy=h/2-.5)
    dist=dict(model="OBCameraDistortionModel.BROWN_CONRADY",**{k:0. for k in ("k1","k2","p1","p2","k3","k4","k5","k6")})
    domain="gemini335_registered_rgb"
    return dict(model="gemini335",pixel_domain=domain,registration="sdk_depth_to_color",alignment="software",
                orientation=dict(coordinate_space=domain,rotation_deg=0,color_mirrored=False,depth_mirrored=False),
                intrinsics=intr,rgb_profile=dict(width=w,height=h),depth_profile=dict(width=w,height=h,depth_unit="mm"),
                distortion=dist)


@unittest.skipUnless(graph is not None,"OpenCV and SciPy required for RGB-D backend")
class LiveGraphTests(unittest.TestCase):
    def test_extrinsic_lever_rotates_before_map_to_odom_composition(self):
        pose=camera_pose((3.,4.,math.pi/2),MOUNT)
        np.testing.assert_allclose(pose[:3,3],[2.9,5.,.92])
        np.testing.assert_allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(pose[:3,:3]),1.)

    def test_incremental_real_geometry_factor_graph_with_planted_odometry_drift(self):
        rng=np.random.default_rng(23)
        xyz=np.column_stack((rng.uniform(-1.,1.,100),rng.uniform(-.68,.68,100),rng.uniform(2.5,4.,100)))
        desc=rng.integers(0,256,(100,32),dtype=np.uint8)
        K=np.array([[280.,0.,160.],[0.,280.,120.],[0.,0.,1.]])
        path=[0.,.28,.70,1.12,.50,0.]
        base=camera_pose((0.,0.,0.),MOUNT)
        world=xyz@base[:3,:3].T+base[:3,3]
        with tempfile.TemporaryDirectory() as td:
            b=_Incremental(td,MOUNT,50)
            def features(sample):
                cam=camera_pose((path[sample.cap],0.,0.),MOUNT)
                relative=(world-cam[:3,3])@cam[:3,:3]
                uv=relative[:,:2]/relative[:,2,None]*[K[0,0],K[1,1]]+K[:2,2]
                features=desc if sample.cap in (0,5) else rng.integers(0,256,(100,32),dtype=np.uint8)
                b.K=K
                return graph.Frame(sample.cap,sample.device_us,uv,relative,features,graph.signature(features),
                                   camera_pose(sample.axle_pose,MOUNT))
            with patch.object(b,"_features",side_effect=features):
                for j,x in enumerate(path):
                    packet=Observation(j,(1,0),1000+1_100_000*j,1000+1_100_000*j,1.1*j,
                                       (x+.08*j/(len(path)-1),0.,0.),None,None,(),{})
                    out=b.observe(packet)
                self.assertEqual(out["visual_edges"],1)
                self.assertEqual(out["spatial_revisits"],1)
                self.assertGreaterEqual(out["loop"]["inliers"],18)
                self.assertLess(np.linalg.norm(b.poses[-1][:3,3]-base[:3,3]),.08)
                np.testing.assert_allclose(b.correction@b.initial[-1],b.poses[-1],atol=1e-10)
                b.checkpoint()
                stored=json.loads((b.folder/"graph.json").read_text())
                self.assertEqual(len(stored["edges"]),len(path))
                loaded,_,_=graph.load_map(b.folder/"map.npz")
                self.assertEqual(len(loaded),len(path))
                self.assertEqual(b.observe(packet)["status"],"unordered")
                packet.epoch=(1,1)
                out=b.observe(packet)
                self.assertEqual(out["keyframes"],1)
                self.assertEqual(out["visual_edges"],0)
                np.testing.assert_array_equal(out["T_map_from_odom"],np.eye(4))

    def test_original_depth_and_static_mask_go_through_spawned_observer(self):
        rng=np.random.default_rng(71)
        image=rng.integers(0,256,(240,320),dtype=np.uint8)
        depth=np.full((480,640),2000,np.uint16)
        def pair(cap,box):
            fields=dict(cap=cap,camera_generation=1,color_device_us=cap*1_000_000,
                        depth_device_us=cap*1_000_000+400,color_exposure_s=float(cap),
                        depth_exposure_s=cap+.0004)
            packet=SimpleNamespace(**fields,image=image,depth_mm=depth,person_boxes=box,binding=binding(640,480))
            mapped=SimpleNamespace(**fields,epoch=0,color_pose=(.2*cap,0.,0.),quality="tracking")
            return packet,mapped
        with tempfile.TemporaryDirectory() as td:
            client=LiveGraph(td,MOUNT).start()
            try:
                p,m=pair(1,None)
                self.assertFalse(client.submit(p,m))
                p,m=pair(1,())
                m.depth_device_us+=1
                self.assertFalse(client.submit(p,m))
                for cap,boxes in ((1,((0.,0.,1.,1.),)),(2,())):
                    p,m=pair(cap,boxes)
                    self.assertTrue(client.submit(p,m))
                    end=time.monotonic()+12
                    while time.monotonic()<end:
                        state=client.poll()
                        if state and state.get("cap")==cap:
                            break
                        time.sleep(.01)
                    else:
                        self.fail("worker did not respond")
                    self.assertEqual(state["status"],"insufficient_static_features" if cap==1 else "keyframe")
                self.assertFalse(client.submit(p,m))
            finally:
                client.close(5.)
            self.assertEqual(client._process.exitcode,0)
            path=next(Path(td).rglob("graph.json"))
            graph_data=json.loads(path.read_text())
            self.assertEqual(graph_data["caps"],[2]);self.assertTrue(graph_data["observation_only"])


if __name__=="__main__":
    unittest.main()
