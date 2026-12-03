import math
import unittest

import numpy as np

from attue.source_free import SourceFree


class SourceFreeTests(unittest.TestCase):
    pose = (0.,0.,0.)
    epoch = (1,3)

    def setUp(self):
        self.s = SourceFree((0.,0.),1.,3.)

    def add(self, cap, grid, pose=None, epoch=None, stamp=None):
        self.s.add(cap,self.epoch if epoch is None else epoch,cap if stamp is None else stamp,
                   self.pose if pose is None else pose,np.asarray(grid,dtype=np.int8))

    def query(self, cells=(1,1), *, pose=None, epoch=None, stamp=3., error=0.):
        codes,caps=self.s.query(cells,epoch=self.epoch if epoch is None else epoch,stamp=stamp,
                                pose=self.pose if pose is None else pose,pose_error_m=error)
        return codes.tolist(),caps.tolist()

    def test_latest_conclusive_frame_per_cell_and_full_current_contacts(self):
        older=np.zeros((4,4),np.int8)
        self.add(1,older)
        older[:]=1
        middle=np.full((4,4),-1,np.int8)
        middle[1,1]=1;middle[1,2]=0
        self.add(2,middle)
        latest=np.full((4,4),-1,np.int8)
        latest[1,2]=1
        self.add(3,latest)
        cells=[[1,1],[1,2],[1,0],[-1,0],[4,2],[1,1]]
        self.assertEqual(self.query(cells),([1,1,0,-1,-1,1],[2,3,1,-1,-1,2]))
        self.assertEqual(self.query([[1,2]],stamp=2.),([0],[2]))

    def test_direct_full_cell_uses_all_overlaps_in_one_rotated_frame(self):
        old=np.full((5,5),-1,np.int8)
        # The query rotates 45 degrees about its centre in the source. Its
        # central square and four edge-neighbours cover the entire diamond.
        old[1,1]=old[0,1]=old[2,1]=old[1,0]=old[1,2]=0
        q=(1.5,1.5-1.5*math.sqrt(2),math.pi/4)
        self.add(1,old)
        self.assertEqual(self.query(pose=q),([0],[1]))
        old[0,1]=-1
        self.s=SourceFree((0.,0.),1.,3.)
        self.add(1,old)
        self.assertEqual(self.query(pose=q),([-1],[-1]))
        old[0,1]=1
        self.add(2,old)
        self.assertEqual(self.query(pose=q),([1],[2]))

    def test_source_edge_and_two_partial_free_views_cannot_certify(self):
        a=np.full((3,4),-1,np.int8)
        a[1,1]=0
        b=np.full_like(a,-1);b[1,2]=0
        self.add(1,a)
        self.add(2,b)
        self.assertEqual(self.query(pose=(.005,0.,0.)),([-1],[-1]))
        self.add(3,np.zeros_like(a))
        self.assertEqual(self.query((1,0),pose=(-.001,0.,0.),stamp=3.5),([-1],[-1]))
        self.assertEqual(self.query((1,0),stamp=3.5),([0],[3]))

    def test_sliver_of_newer_occupied_prevents_older_complete_floor(self):
        self.add(1,np.zeros((4,4),np.int8))
        g=np.full((4,4),-1,np.int8);g[1,2]=1
        self.add(2,g)
        self.assertEqual(self.query(pose=(.0001,0.,0.)),([1],[2]))
        self.assertEqual(self.query(),([0],[1]))

    def test_registration_bound_checks_neighbours_but_current_frame_is_exact(self):
        g=np.zeros((6,6),np.int8);g[2,2]=1
        self.add(1,g)
        self.assertEqual(self.query((1,1),error=0.),([0],[1]))
        self.assertEqual(self.query((1,1),error=.02),([1],[1]))
        self.assertEqual(self.query((1,1),stamp=1.,error=.02),([0],[1]))
        self.assertEqual(self.query((1,1),error=.51),([-1],[-1]))
        self.assertEqual(self.query((4,1),error=.02),([0],[1]))

    def test_ttl_epoch_and_bounded_immutable_history(self):
        self.s=SourceFree((0,0),1.,3.,max_frames=2)
        self.add(1,[[0]])
        self.assertEqual(self.query((0,0),stamp=4.),([0],[1]))
        self.assertEqual(self.query((0,0),stamp=4.001),([-1],[-1]))
        self.add(2,[[-1]])
        self.add(3,[[-1]])
        self.assertEqual(self.query((0,0)),([-1],[-1]))
        self.add(1,[[1]],epoch=(2,3),stamp=.3)
        self.assertEqual(self.query((0,0)),([-1],[-1]))
        self.assertEqual(self.query((0,0),epoch=(2,3),stamp=.3),([1],[1]))

    def test_registration_metadata_and_duplicate_capture_cannot_disagree(self):
        self.add(1,[[0]])
        self.add(1,[[0]])  # exact retry
        with self.assertRaises(ValueError):
            self.add(1,[[1]])
        with self.assertRaises(ValueError):
            self.add(2,[[0]],pose=(math.nan,0.,0.))
        with self.assertRaises(ValueError):
            self.query((0,0),stamp=1.,pose=(.01,0,0))
        with self.assertRaises(ValueError):
            self.query((0.2,0.3))


if __name__=="__main__":
    unittest.main()
