import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from experimental.slam.graph import Frame, geometry, load_map, optimise, save_map, signature, transform
from experimental.slam.relocalize import locate


class SlamGeometryTests(unittest.TestCase):
    def setUp(self):
        self.K=np.array([[380.,0.,319.5],[0.,382.,179.5],[0.,0.,1.]])
        rng=np.random.default_rng(901)
        self.world=np.column_stack((rng.uniform(-1,1,100),rng.uniform(-.65,.65,100),rng.uniform(2.,4.,100)))
        self.desc=rng.integers(0,256,(100,32),dtype=np.uint8)

    def camera(self,cap,pose):
        xyz=(self.world-pose[:3,3])@pose[:3,:3]
        uv=xyz[:,:2]/xyz[:,2,None]*self.K[(0,1),(0,1)]+self.K[:2,2]
        return Frame(cap,cap*1000000,uv,xyz,self.desc,signature(self.desc),pose)

    def test_forward_reverse_pnp_and_negative_depth_evidence(self):
        a=self.camera(1,np.eye(4))
        pose=transform(Rotation.from_euler("y",9,degrees=True).as_matrix(), [.2,.1,.05])
        b=self.camera(2,pose)
        est,diagnostic=geometry(a,b,self.K)
        np.testing.assert_allclose(est,pose,atol=1e-6)
        self.assertEqual(diagnostic["inliers"],100)
        b.points=np.roll(b.points,18,axis=0)
        self.assertIsNone(geometry(a,b,self.K))

    def test_graph_closure_distributes_drift_and_fixed_node_stays_still(self):
        poses=[]
        for x,y in ((0.,0.),(1.02,0.),(1.04,1.),(.06,1.),(.08,0.)):
            poses.append(transform(np.eye(3),[x,y,0.]))
        edges=[(i,i+1,np.linalg.inv(poses[i])@poses[i+1],"odom") for i in range(4)]
        reference,_=optimise(poses,edges)
        np.testing.assert_allclose(reference,poses,atol=1e-8)
        edges.append((0,4,np.eye(4),"visual"))
        revised,stats=optimise(poses,edges)
        self.assertLess(np.linalg.norm(revised[-1,:3,3]),.03)
        self.assertLess(stats["scaled_rms_after"],stats["scaled_rms_before"])
        np.testing.assert_array_equal(revised[0],poses[0])

    def test_map_reload_and_consensus_reject_duplicate_looking_incompatible_locations(self):
        a=self.camera(1,np.eye(4))
        b=self.camera(2,transform(np.eye(3),[.15,.02,0.]))
        q=self.camera(4,transform(np.eye(3),[.3,.1,.01]))
        location=q.pose.copy()
        q.pose=None
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"map.npz"
            save_map(p,[a,b],np.stack([a.pose,b.pose]),self.K,"source")
            atlas,K,source=load_map(p)
            self.assertEqual(source,"source")
            result=locate(atlas,q,[0,1],K)
        self.assertEqual(result["status"],"localized")
        np.testing.assert_allclose(result["pose"],location,atol=1e-6)
        self.assertEqual(locate(atlas,q,[0],K)["status"],"insufficient_map_references")
        atlas[1].pose[0,3]+=2.
        self.assertEqual(locate(atlas,q,[0,1],K)["status"],"reference_poses_disagree")


if __name__=="__main__":
    unittest.main()

