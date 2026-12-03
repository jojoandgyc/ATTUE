"""Fine-grid route safety remains authoritative under the coarse ordering guide."""
import hashlib
import json
import math
from pathlib import Path
import unittest

import numpy as np

from attue.exploration_route import select_route
from attue.live_planner import MEASURED_BODY
from attue.planner import Grid,Pose,Footprint,body_box

ROOT=Path(__file__).resolve().parents[1]
RUN=Path('/home/topeet/Desktop/ATTUE/runs/run_20261123_111804_11b61d84')


def partition():
    floor=np.zeros((39,48),np.int8)
    floor[[0,-1],:]=1;floor[:,[0,-1]]=1;floor[:24,21]=1
    return floor.repeat(4,axis=0).repeat(4,axis=1)


class NativeExplorationRouteTest(unittest.TestCase):
    def select(self,cells,**overrides):
        args=dict(max_expansions=192,frontier_candidates=8)
        args.update(overrides)
        return select_route(cells,(0.,0.),.05,(2.1,2.7,0.),(7.9,2.7),MEASURED_BODY,**args)

    def test_five_cm_partition_fits_budget_and_every_sample_keeps_whole_body_known_free(self):
        cells=partition();before=cells.copy()
        route=self.select(cells)
        self.assertEqual((route.status,route.kind),('found','last_seen'))
        self.assertLessEqual(route.expanded,96)
        self.assertLess(math.dist(route.poses[-1][:2],(7.9,2.7)),.05)
        self.assertGreater(max(p[1] for p in route.poses),5.)
        fine=Grid.from_cells(cells,.05)
        for pose in route.poses:
            self.assertTrue(fine.box_clear(*body_box(Pose(*pose),MEASURED_BODY)),pose)
        np.testing.assert_array_equal(cells,before)

    def test_reached_last_seen_frontier_phase_uses_goal_heading_with_192_budget(self):
        # Exact stalled pose from the coherent 20-cm closed-loop fixture after
        # last-seen arrival; the far unknown band retains its physical fence.
        cells=partition()[::4,::4].copy()
        cells[1:-1,45:-1]=-1
        original=cells.copy()
        start=(8.430318399054464,2.310764170126112,4.871333968732454)
        route=select_route(cells,(0.,0.),.2,start,(7.9,2.7),MEASURED_BODY,
            prefer_last_seen=False,max_expansions=192,frontier_candidates=8)
        self.assertEqual((route.status,route.kind),('found','frontier'))
        self.assertLessEqual(route.expanded,192)
        desired=math.atan2(route.frontier_xy[1]-route.goal_xy[1],
                           route.frontier_xy[0]-route.goal_xy[0])
        self.assertLessEqual(abs(math.remainder(route.poses[-1][2]-desired,2*math.pi)),
                             math.pi/8+1e-9)
        # Independently preserve the whole body in the original cell evidence,
        # including unknowns, and in its equivalent finer 5-cm representation.
        for resolution,evidence in ((.2,cells),(.05,cells.repeat(4,0).repeat(4,1))):
            grid=Grid.from_cells(evidence,resolution)
            for pose in route.poses:
                self.assertTrue(grid.box_clear(*body_box(Pose(*pose),MEASURED_BODY)),pose)
        np.testing.assert_array_equal(cells,original)

    def test_five_cm_mid_route_keeps_full_budget_for_observed_last_seen_goal(self):
        cells=partition()
        cells[4:-4,180:-4]=-1
        original=cells.copy()
        start=(2.687445072146594,5.108907660081265,.085271571790965)
        route=select_route(cells,(0.,0.),.05,start,(7.9,2.7),MEASURED_BODY,
            max_expansions=192,frontier_candidates=8)
        self.assertEqual((route.status,route.kind),('found','last_seen'))
        self.assertLessEqual(route.expanded,192)
        self.assertGreater(route.expanded,96)  # Previous fixed half-budget failed.
        fine=Grid.from_cells(cells,.05)
        for pose in route.poses:
            self.assertTrue(fine.box_clear(*body_box(Pose(*pose),MEASURED_BODY)),pose)
        np.testing.assert_array_equal(cells,original)

    def test_really_unreachable_known_goal_leaves_only_remaining_budget_for_frontier(self):
        # A deliberately small synthetic footprint keeps the sealed component
        # exhaustible well before 192; no solver result or geometry is mocked.
        cells=np.ones((12,20),np.int8)
        cells[4,3:8]=0;cells[4,8]=-1;cells[4,15]=0
        route=select_route(cells,(0.,0.),.2,(.9,.9,0.),(3.1,.9),Footprint(.05,.05,.05),
            max_expansions=192,frontier_candidates=8)
        self.assertIn(route.status,('found','at_goal'))
        self.assertEqual(route.kind,'frontier')
        self.assertGreater(route.expanded,1)
        self.assertLessEqual(route.expanded,192)

    def test_unobserved_last_seen_location_still_uses_full_frontier_budget_directly(self):
        cells=partition()[::4,::4].copy()
        cells[:,39:]=-1;cells[:29,21]=1
        route=select_route(cells,(0.,0.),.2,(2.1,2.7,0.),(9.1,4.),MEASURED_BODY,
            max_expansions=192,frontier_candidates=8)
        self.assertEqual((route.status,route.kind),('found','frontier'))
        self.assertLessEqual(route.expanded,192)

    def test_single_fine_cell_thick_occupied_or_unknown_wall_is_not_lost_in_coarse_guide(self):
        for code in (1,-1):
            with self.subTest(cell_code=code):
                cells=partition();cells[:,84]=code
                original=cells.copy()
                route=self.select(cells,search_frontiers=False)
                self.assertNotIn(route.status,('found','at_goal'))
                self.assertFalse(route.poses)
                self.assertLessEqual(route.expanded,192)
                np.testing.assert_array_equal(cells,original)

    def test_apparently_open_coarse_gap_cannot_fit_620mm_body_through_500mm_gap(self):
        cells=partition();cells[:,84]=1
        cells[49:59,84]=0
        route=self.select(cells,search_frontiers=False)
        self.assertNotIn(route.status,('found','at_goal'))
        self.assertFalse(route.poses)

    def test_native_fine_grid_origin_and_nonzero_start_heading_preserve_clearance(self):
        cells=partition();origin=(-11.,8.)
        route=select_route(cells,origin,.05,(-8.9,10.7,math.pi/2),(-3.1,10.7),
                           MEASURED_BODY,max_expansions=192,frontier_candidates=8)
        self.assertEqual((route.status,route.kind),('found','last_seen'))
        self.assertEqual(route.poses[0],(-8.9,10.7,math.pi/2))
        fine=Grid.from_cells(cells,.05)
        for x,y,yaw in route.poses:
            self.assertTrue(fine.box_clear(*body_box(Pose(x-origin[0],y-origin[1],yaw),MEASURED_BODY)))

    @unittest.skipUnless((ROOT/'recorded-exploration-audit.json').is_file() and RUN.is_dir(),
                         'requires original recorded frame geometry, never synthetic replacements')
    def test_six_real_native_frames_keep_unknown_start_blocked_and_unchanged(self):
        source=json.loads((ROOT/'recorded-exploration-audit.json').read_text())
        tested=0
        for row in source['cases']:
            if not row['target_metric_frame_verified']:
                continue  # CAP1219 has no verified same-epoch world target.
            with self.subTest(cap=row['cap']):
                archive=Path(row['archive'])
                self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(),row['archive_sha256'])
                with np.load(archive,allow_pickle=False) as data:cells=data['current'].copy()
                before=cells.copy()
                px,py,yaw=row['canonical_pose'];tx,ty=row['target_xy']
                dx,dy=tx-px,ty-py;cs,sn=math.cos(yaw),math.sin(yaw)
                target=(cs*dx+sn*dy,-sn*dx+cs*dy)
                route=select_route(cells,(-.5,-4.),.05,(0.,0.,0.),target,MEASURED_BODY,
                                   max_expansions=192,frontier_candidates=8)
                self.assertEqual(route.status,'start_blocked')
                self.assertFalse(route.poses)
                self.assertEqual(route.expanded,0)
                np.testing.assert_array_equal(cells,before)
                tested+=1
        self.assertEqual(tested,6)


if __name__=='__main__':unittest.main()
