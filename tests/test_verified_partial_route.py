"""Synthetic fine-grid evidence for opt-in bounded last-seen prefixes.

The real search exhausts its actual 192-node budget. No solver outcomes,
unknown cells, or parent edges are mocked into a successful route.
"""
import inspect
import math
import unittest

import numpy as np

from attue.exploration_route import select_route
from attue.live_planner import MEASURED_BODY
from attue.planner import Grid,Pose,Segment,body_box,swept_clear


class VerifiedPartialRouteTest(unittest.TestCase):
    resolution=.05
    start=(2.1,2.7,0.)
    target=(7.9,2.7)

    def evidence(self,code=1,column=84):
        cells=np.zeros((156,192),np.int8)
        cells[[0,-1],:]=1;cells[:,[0,-1]]=1
        # A single native 5-cm barrier seals the two observed components.
        cells[:,column]=code
        return cells

    def select(self,cells,**kwargs):
        options=dict(max_expansions=192,frontier_candidates=8,
                     search_frontiers=False)
        options.update(kwargs)
        return select_route(cells,(0.,0.),self.resolution,self.start,
                            self.target,MEASURED_BODY,**options)

    def assert_measured_parent_sweep(self,cells,route):
        grid=Grid.from_cells(cells,self.resolution)
        self.assertEqual(route.poses[0],self.start)
        for entry in route.poses:
            self.assertTrue(grid.box_clear(*body_box(Pose(*entry),MEASURED_BODY)),entry)
        # Recover each short constant-curvature interval from actual returned
        # poses, then independently check its entire swept chassis, not only
        # the axle or endpoint. No unknowns are rewritten for this check.
        for a,b in zip(route.poses,route.poses[1:]):
            angle=b[2]-a[2]
            chord=math.dist(a[:2],b[:2])
            distance=(chord if abs(angle)<1e-12 else
                      chord/(math.sin(angle/2)/(angle/2)))
            segment=Segment(distance,angle)
            reached=segment.advance(Pose(*a))
            self.assertLess(math.dist((reached.x,reached.y),b[:2]),1e-8)
            self.assertTrue(swept_clear(grid,Pose(*a),segment,MEASURED_BODY,(-1.,-1.),0.),(a,b))

    def test_prefix_is_opt_in_and_default_failure_is_unchanged(self):
        self.assertIs(inspect.signature(select_route).parameters['allow_prefix'].default,False)
        cells=self.evidence()
        default=self.select(cells)
        explicit=self.select(cells,allow_prefix=False)
        self.assertEqual(default,explicit)
        self.assertEqual(default.status,'search_limit')
        self.assertEqual(default.expanded,192)
        self.assertFalse(default.poses)
        self.assertIsNone(default.goal_xy)

    def test_budget_192_returns_only_verified_progress_with_explicit_partial_status(self):
        cells=self.evidence();original=cells.copy()
        route=self.select(cells,allow_prefix=True)
        self.assertEqual((route.status,route.kind),('partial_route','last_seen'))
        self.assertEqual(route.expanded,192)
        self.assertGreater(math.dist(route.poses[0][:2],route.poses[-1][:2]),.5)
        self.assertGreater(math.dist(self.start[:2],self.target)-
                           math.dist(route.poses[-1][:2],self.target),.3)
        self.assertLess(math.dist(route.goal_xy,route.poses[-1][:2]),1e-9)
        self.assertNotEqual(route.goal_xy,self.target)
        self.assertIsNone(route.frontier_xy)
        self.assert_measured_parent_sweep(cells,route)
        np.testing.assert_array_equal(cells,original)

    def test_unknown_barrier_remains_unknown_and_prefix_never_crosses_it(self):
        cells=self.evidence(-1);original=cells.copy()
        route=self.select(cells,allow_prefix=True)
        self.assertEqual(route.status,'partial_route')
        self.assertEqual(route.expanded,192)
        self.assertLess(route.goal_xy[0]+MEASURED_BODY.front,84*self.resolution)
        self.assert_measured_parent_sweep(cells,route)
        np.testing.assert_array_equal(cells,original)
        self.assertTrue((cells[:,84]==-1).all())

    def test_frontier_search_cannot_return_last_seen_partial_prefix(self):
        cells=self.evidence();cells[:,156:]=-1
        original=cells.copy()
        route=self.select(cells,allow_prefix=True,search_frontiers=True,
                          prefer_last_seen=False)
        self.assertEqual(route.status,'search_limit')
        self.assertEqual(route.expanded,192)
        self.assertFalse(route.poses)
        self.assertIsNone(route.goal_xy)
        np.testing.assert_array_equal(cells,original)

    def test_budget_exhaustion_with_insufficient_progress_does_not_invent_prefix(self):
        # This closer measured partition leaves no useful >50cm-displacement
        # prefix with >30cm progress; pure turning or lateral wandering must
        # not be promoted merely because the search consumed its budget.
        cells=self.evidence(column=68)
        route=self.select(cells,allow_prefix=True)
        self.assertEqual(route.status,'search_limit')
        self.assertEqual(route.expanded,192)
        self.assertFalse(route.poses)
        self.assertIsNone(route.goal_xy)

    def test_unknown_start_contact_stays_blocked_even_with_prefix_enabled(self):
        cells=self.evidence();cells[54,45]=-1
        original=cells.copy()
        route=self.select(cells,allow_prefix=True)
        self.assertEqual(route.status,'start_blocked')
        self.assertEqual(route.expanded,0)
        self.assertFalse(route.poses)
        np.testing.assert_array_equal(cells,original)


if __name__=='__main__':unittest.main()
