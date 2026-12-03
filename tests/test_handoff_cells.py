"""Local control-grid handoff with synthetic axle poses, no hardware."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from attue.handoff_cells import _contacts, complete_current
from attue.source_sweep import patch_evidence


class HandoffCellsTest(unittest.TestCase):
    def setUp(self):
        self.shape = (41,41)
        self.origin = (-2.05,-2.05)
        self.res = .1
        self.epoch = (2,3)
        self.pose = (0.,0.,0.)
        self.unknown = np.full(self.shape,-1,np.int8)
        self.mask = np.zeros(self.shape,bool)
        self.anchor = SimpleNamespace(depth_exposure_s=1.,camera_generation=2,epoch=3,
                        pose=self.pose,quality="tracking",origin=self.origin,resolution=self.res,
                        grid=self.unknown.copy(),static=self.unknown.copy(),dynamic=self.mask.copy())

    def complete(self, *, grid=None, static=None, dynamic=None, pose=None, t=1.2, middle=(), epoch=None):
        return complete_current(self.unknown if grid is None else grid,
            self.unknown if static is None else static,self.mask if dynamic is None else dynamic,
            self.pose if pose is None else pose,t,self.epoch if epoch is None else epoch,
            self.anchor,middle,origin=self.origin,resolution=self.res)

    def test_anchor_floor_and_hits_follow_half_turn_and_translation(self):
        self.anchor.static[20,26] = 0    # x=+0.6, y=0 in the visual anchor
        self.anchor.grid[19,26] = 1     # hit measured with missing semantic boxes
        self.anchor.dynamic[21,26] = True
        self.anchor.grid[21,26] = 1
        self.anchor.static[20,2] = 0    # too far from current axle to transfer
        old = self.anchor.static.copy()
        result, moving = self.complete(pose=(.10,0.,np.pi))
        self.assertEqual(result[20,15],0)
        self.assertEqual(result[21,15],1)
        self.assertTrue(moving[19,15])
        self.assertEqual(result[20,39],-1)
        np.testing.assert_array_equal(self.anchor.static,old)
        for grid in (result,moving):
            self.assertFalse(grid.flags.writeable)
            with self.assertRaises(ValueError):
                grid.setflags(write=True)

    def test_current_clear_and_hits_override_all_older_observations(self):
        self.anchor.static[:,:] = 0
        self.anchor.dynamic[20,20] = self.anchor.dynamic[22,20] = True
        previous = self.unknown.copy()
        previous[20,20] = previous[20,21] = previous[22,20] = 1
        current = self.unknown.copy()
        current[20,20],current[20,22] = 0,1
        dyn = self.mask.copy()
        dyn[21,20] = True
        result, moving = self.complete(grid=current,dynamic=dyn,middle=[(1.1,self.pose,previous)])
        self.assertEqual(result[20,20],0)
        self.assertFalse(moving[20,20])
        self.assertEqual(result[20,22],1)
        self.assertEqual(result[20,21],1)
        self.assertTrue(moving[21,20])
        self.assertTrue(moving[22,20])

    def test_intermediate_unclassified_hit_blocks_earlier_floor_or_unknown(self):
        self.anchor.static[21,20] = 0
        middle = self.unknown.copy()
        middle[20,21] = middle[20,22] = 1
        result, _ = self.complete(middle=[(1.1,(0.,0.,np.pi/2),middle)])
        self.assertEqual(result[21,20],1)    # anchor had reported free
        self.assertEqual(result[22,20],1)    # anchor had no observation

    def test_empty_pose_anchor_projects_only_real_intermediate_contacts(self):
        raw = self.unknown.copy()
        raw[20,21] = 1
        with patch('attue.handoff_cells._project',side_effect=AssertionError('empty anchor has no evidence')):
            result,moving = self.complete(middle=[(1.1,(0.,0.,np.pi/2),raw)])
        self.assertEqual(result[21,20],1)
        self.assertEqual(result[20,20],-1)
        self.assertFalse(moving.any())

    def test_rotated_free_requires_whole_cell_and_contact_any_positive_overlap(self):
        self.anchor.grid[20,20] = 0
        result,_ = self.complete(pose=(0.,0.,np.pi/4))
        self.assertEqual(result[20,20],-1)   # four corners miss the source square
        self.anchor.grid[20,21] = 1
        result,_ = self.complete(pose=(0.,0.,np.pi/4))
        self.assertEqual(result[20,20],1)    # only a corner touches the neighbour

    def test_sparse_hit_selection_matches_full_rectangle_test_at_grid_boundaries(self):
        rng = np.random.default_rng(714)
        source = (rng.random(self.shape) < .025).astype(np.int8)
        rows, cols = np.indices(self.shape).reshape(2,-1)
        x, y = self.origin[0]+(cols+.5)*self.res, self.origin[1]+(rows+.5)*self.res
        for angle in (-np.pi,.03,-.74,1.12):
            previous = (.03,-.26,-.14)
            now = (.62,-.28,angle)
            hits = _contacts(source,now,previous,(rows,cols),(x,y),self.origin,self.res)
            full = patch_evidence(source,self.origin,self.res,now,previous,x,y,self.res/2,self.res/2)
            np.testing.assert_array_equal(hits,full==1)

    def test_rejects_discontinuous_reversed_or_foreign_history_keeps_current_hits(self):
        self.anchor.static[20,20] = 0
        current = self.unknown.copy()
        current[20,19] = 1
        options = [
            dict(epoch=(2,4)),dict(epoch=(3,3)),dict(t=.99),dict(t=1.36),
            dict(t=1.61,middle=[(1.30,self.pose,self.unknown)]),
            dict(middle=[(1.11,self.pose,self.unknown),(1.10,self.pose,self.unknown)]),
            dict(middle=[(1.20,self.pose,self.unknown)]),
            dict(middle=[(1.10,None,self.unknown)]),
        ]
        for kwargs in options:
            with self.subTest(kwargs=list(kwargs)):
                result,_ = self.complete(grid=current,**kwargs)
                self.assertEqual(result[20,20],-1)
                self.assertEqual(result[20,19],1)
        result,_ = self.complete(t=1.60,middle=[(1.30,self.pose,self.unknown)])
        self.assertEqual(result[20,20],0)

    def test_missing_or_lost_anchor_keeps_unlabelled_hits_and_produces_independent_outputs(self):
        grid = self.unknown.copy()
        grid[20,20] = 1
        self.anchor.quality = "lost"
        for anchor in (self.anchor,None):
            self.anchor = anchor
            result, dynamic = self.complete(grid=grid)
            grid[20,20] = 0
            self.assertEqual(result[20,20],1)
            self.assertFalse(dynamic[20,20])
            grid[20,20] = 1


if __name__ == "__main__":
    unittest.main()
