"""Independent, hand-computable source-grid and newly swept corridor cases."""
import math
import unittest

import numpy as np

from attue.planner import Footprint
from attue.source_sweep import patch_evidence, straight_from_sources


class SourceSweepTests(unittest.TestCase):
    res = .1
    origin = (-.2, -.3)
    base = (0., 0., 0.)
    body = Footprint(.20, .09, .20)

    def grid(self, code=-1):
        return np.full((6,9),code,np.int8)

    def row(self,cap,t,grid,epoch=1,pose=None):
        return cap,epoch,t,self.base if pose is None else pose,grid

    def sweep(self, rows, ttl=2):
        return straight_from_sources(rows,30,self.origin,self.res,self.body,ttl,length=.20,step=.05)

    def test_newer_free_replaces_old_hits_only_where_fully_observed(self):
        past=self.grid(0)
        past[2:4,4]=1
        current=self.grid()
        current[2,4]=0
        rows=[self.row(10,1.,past),self.row(30,2.,current)]
        half=self.sweep(rows)
        self.assertEqual((half["first_strip_free"],half["first_strip_total"]),(2,4))
        self.assertEqual(half["first_strip_sources"],[30])
        self.assertEqual(half["first_unresolved_strip"]["occupied_sources"],[10])
        current[3,4]=0
        full=self.sweep(rows)
        self.assertAlmostEqual(full["direct_prefix_m"],.20)
        self.assertIsNone(full["first_unresolved_strip"])

    def test_uncovered_sliver_cannot_be_promoted_to_free_by_center_sampling(self):
        g=np.array([[0,-1,1]],np.int8)
        def at(x):
            return int(patch_evidence(g,(0,0),.1,self.base,self.base,np.array([x]),
                                      np.array([.05]),.04,.04)[0])
        # The centre at 0.065 m is in free space, but its right edge enters unknown by 5 mm.
        self.assertEqual(at(.06),0)
        self.assertEqual(at(.065),-1)
        # At .165 m the same patch enters an occupied cell by 5 mm.
        self.assertEqual(at(.165),1)

    def test_rotated_original_cell_boundary_compared_in_source_frame(self):
        # 90° rotation about (1,0) makes source cell [0,.1]² occupy
        # x=[.9,1], y=[0,.1] in the current frame.
        g=np.zeros((20,20),np.int8); g[10,10]=1
        q=patch_evidence(g,(-1.,-1.),.1,self.base,(1.,0.,math.pi/2),
                         np.array([.95,1.05,1.049]),np.array([.05]*3),.05,.05)
        self.assertEqual(q.tolist(),[1,0,1])  # aligned, edge-only contact, 1 mm intrusion

    def test_measured_current_body_hit_blocks_even_with_fully_observed_new_strip(self):
        occupied=self.grid(0)
        occupied[3,2]=1  # x=[0,.1], y=[0,.1] lies inside the current chassis
        result=self.sweep([self.row(30,4.,occupied)])
        self.assertEqual(result["current_body_hits"],[[3,2]])
        self.assertEqual(result["direct_prefix_m"],0.)
        self.assertAlmostEqual(result["new_sweep_free_m"],.2)
        # The same historical return is not a current body hit and adds no new swept area.
        result=self.sweep([self.row(20,3.,occupied),self.row(30,4.,self.grid())])
        self.assertEqual(result["current_body_hits"],[])
        self.assertAlmostEqual(result["direct_prefix_m"],.2)

    def test_front_edge_only_contact_covered_by_first_new_strip(self):
        g=self.grid(0); g[2,4]=1  # x=[.2,.3], starts exactly at the front edge
        result=self.sweep([self.row(30,2.,g)])
        self.assertEqual(result["current_body_hits"],[])
        self.assertEqual(result["direct_prefix_m"],0)
        self.assertEqual(result["first_unresolved_strip"]["occupied_sources"],[30])

    def test_expired_future_and_other_epoch_evidence_cannot_fill_unknown(self):
        clear=self.grid(0)
        blank=self.grid()
        rows=[self.row(10,3.,clear),self.row(11,4.8,clear,epoch=0),
              self.row(30,5.,blank),self.row(40,5.1,clear)]
        boundary=self.sweep(rows,ttl=2.)
        self.assertAlmostEqual(boundary["direct_prefix_m"],.2)
        self.assertEqual(boundary["first_strip_sources"],[10])
        expired=self.sweep(rows,ttl=1.999)
        self.assertEqual(expired["direct_prefix_m"],0)
        self.assertEqual(expired["first_unresolved_strip"]["unknown_patches"],4)
        self.assertEqual(expired["first_unresolved_strip"]["occupied_patches"],0)

    def test_out_of_order_history_cannot_erase_newer_measured_obstacle(self):
        old=self.grid(0)
        newer=self.grid(0); newer[2:4,4]=1
        rows=[self.row(20,2.,newer),self.row(10,1.,old),self.row(30,3.,self.grid())]
        result=self.sweep(rows)
        self.assertEqual(result["direct_prefix_m"],0)
        self.assertEqual(result["first_unresolved_strip"]["occupied_sources"],[20])

    def test_duplicate_focus_in_epoch_requires_disambiguation(self):
        rows=[self.row(30,1.,self.grid(0)),self.row(30,1.1,self.grid(1))]
        with self.assertRaises(ValueError):
            self.sweep(rows)


if __name__=="__main__":
    unittest.main()
