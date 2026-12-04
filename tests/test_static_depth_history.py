"""Registered depth clearance for sparse, elevated static hits near a person."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from attue.evidence_map import cleared_by_depth
from attue.static_depth_history import StaticDepthSamples, sparse_static_samples
from attue.unified_routes import RouteMap, _MapHistory
from test_person_edge_history import GEOM, LEG, MOUNT, POSE, SLEEVE


ORIGIN = (0., -1.)
CELL = (20, 40)
FAR = np.full((100, 100), 3200, np.uint16)


def exposure(t, points=(), *, depth=None, cell_value=-1, pose=POSE):
    cells = np.full((42, 62), -1, np.int8)
    cells[CELL] = 1 if points else cell_value
    samples = (StaticDepthSamples(np.asarray(points), np.array([CELL]), np.array([len(points)]))
               if points else None)
    camera = (depth, GEOM, MOUNT) if depth is not None else None
    return RouteMap(cells, ORIGIN, .05, pose, t, int(t*100), static=cells, edge_depth=camera,
                    static_depth_samples=samples)


def world_cell(geom, point=LEG):
    i, j = np.floor((np.array(point[:2]) - geom.origin) / geom.resolution).astype(int)
    return geom.cells[j, i]


class StaticDepthHistoryTests(unittest.TestCase):
    def setUp(self):
        self.history = _MapHistory(.05, 7.)

    def fuse(self, frame, epoch=1, history=None):
        return (history or self.history).update(frame, epoch, frame.cap)

    def test_single_exposure_loses_direction_vote_only_and_cannot_refresh_its_own_ttl(self):
        hit = exposure(1., [SLEEVE, SLEEVE])
        self.assertIsNone(self.fuse(hit).direction_grid)
        self.assertIsNone(self.fuse(hit).direction_grid)
        holes = np.zeros_like(FAR)
        old = self.fuse(exposure(1.4, depth=holes))
        i, j = np.floor((np.array(SLEEVE[:2])-old.origin)/old.resolution).astype(int)
        self.assertEqual(old.grid.rows[j][i], '#')
        self.assertEqual(old.direction_grid.rows[j][i], '?')
        self.assertEqual(world_cell(old), 1)
        expired = self.fuse(exposure(13.1, depth=holes))
        self.assertIsNone(expired.direction_grid)
        self.assertNotEqual(world_cell(expired), 1)

    def test_reobserved_thin_obstacle_keeps_direction_vote_until_last_observation_expires(self):
        self.fuse(exposure(1., [LEG]))
        self.fuse(exposure(2., [LEG]))
        for t in (2.5, 13.1):
            geom = self.fuse(exposure(t))
            self.assertEqual(world_cell(geom), 1)
            self.assertIsNone(geom.direction_grid)
        self.assertNotEqual(world_cell(self.fuse(exposure(14.1))), 1)

    def test_different_heights_are_not_two_observations_of_same_surface(self):
        self.fuse(exposure(1., [SLEEVE]))
        self.fuse(exposure(2., [LEG]))
        old = self.fuse(exposure(2.2))
        self.assertIsNotNone(old.direction_grid)
        self.assertEqual(world_cell(old), 1)

    def test_independent_ordinary_or_current_dynamic_occupancy_survives_in_direction_grid(self):
        for dynamic in (False, True):
            history = _MapHistory(.05, 7.)
            self.fuse(exposure(1., [SLEEVE]), history=history)
            support = exposure(2., cell_value=1)
            if dynamic:
                support = replace(support, static=np.full_like(support.cells, -1), dynamic=support.cells==1)
            for frame in (support, exposure(2.2)):
                geom = self.fuse(frame, history=history)
                self.assertEqual(world_cell(geom), 1)
                self.assertIsNone(geom.direction_grid)

    def test_entire_live_edge_square_counts_even_if_its_point_is_in_neighbouring_world_cell(self):
        self.fuse(exposure(1., [SLEEVE]))
        newer = exposure(1.4, pose=(0., .02, 0.))
        current = newer.cells.copy()
        current[19, 40] = 1
        # The observed square spans world Y [-.03,.02], but the edge sample
        # (world Y=-.02) alone falls just outside the old square Y [0,.05].
        edge = SimpleNamespace(points=np.array([[2.02, -.04, .72]]), cells=np.array([[19, 40]]))
        actual = self.fuse(replace(newer, cells=current, person_edges=edge))
        self.assertIsNone(actual.direction_grid)
        self.assertEqual(world_cell(actual), 1)

    def test_same_xy_desk_and_sleeve_require_rays_at_each_height(self):
        self.fuse(exposure(1., [SLEEVE, LEG]))
        seen_under_table = FAR.copy()
        seen_under_table[:47] = 0
        self.assertEqual(world_cell(self.fuse(exposure(2., depth=seen_under_table, cell_value=0))), 1)
        self.assertEqual(self.history.static_depth.cleared, 1)
        np.testing.assert_allclose(self.history.static_depth.sources[0].points, [SLEEVE])
        seen_under_table[:47] = 1300  # an occluder in front of the table
        self.assertEqual(world_cell(self.fuse(exposure(3., depth=seen_under_table, cell_value=0))), 1)
        self.assertNotEqual(world_cell(self.fuse(exposure(4., depth=FAR, cell_value=0))), 1)

    def test_same_height_witness_in_a_corner_or_missing_central_pixel(self):
        # The point is at (49, 41). A foreground return off the old five-pixel
        # stencil vetoes clearance even though the centre and all corners see through.
        points = np.asarray([SLEEVE])
        depth = FAR.copy()
        depth[41, 50] = 2020
        self.assertFalse(cleared_by_depth(points, POSE, GEOM, MOUNT, depth, full_patch=True)[0])
        depth[41, 50] = 0
        depth[41, 49] = 0
        self.assertFalse(cleared_by_depth(points, POSE, GEOM, MOUNT, depth, full_patch=True)[0])
        depth[41, 49] = 3200
        self.assertTrue(cleared_by_depth(points, POSE, GEOM, MOUNT, depth, full_patch=True)[0])
        depth[39:41, 47:51] = 0
        self.assertFalse(cleared_by_depth(points, POSE, GEOM, MOUNT, depth, full_patch=True)[0])

    def test_duplicate_exposure_and_cancelled_fork_do_not_rewrite_static_grid(self):
        hit = exposure(1., [SLEEVE])
        first = self.fuse(hit)
        self.fuse(hit)
        fork = self.history.fork()
        self.assertNotEqual(world_cell(self.fuse(exposure(2., depth=FAR), history=fork)), 1)
        self.assertEqual(world_cell(first), 1)
        self.assertEqual(world_cell(self.fuse(exposure(2.))), 1)
        self.assertEqual(hit.static[CELL], 1)
        self.assertNotEqual(world_cell(self.fuse(exposure(3., depth=FAR))), 1)

    def test_cross_gap_hits_cannot_be_cleared_using_uncertain_camera_pose(self):
        class WithGap:
            def recent_wheel_bridges(self, epoch, begin, end):
                return (SimpleNamespace(start_s=1.2, end_s=1.6),) if begin < 1.2 and end >= 1.6 else ()

            def gap_map_error(self, epoch, begin, end):
                return .04, .02

        self.history.wheel_world = WithGap()
        self.fuse(exposure(1., [LEG]))
        uncertain = self.fuse(exposure(2., depth=FAR, cell_value=0))
        self.assertEqual(world_cell(uncertain), 1)
        self.assertIsNone(uncertain.direction_grid)
        # Keep the hit until its genuine original TTL, or replacement of the epoch.
        self.assertEqual(self.history.static_depth.cleared, 0)
        self.assertNotEqual(world_cell(self.fuse(exposure(14., depth=FAR))), 1)
        self.fuse(exposure(15., [LEG]))
        self.assertNotEqual(world_cell(self.fuse(exposure(.1), epoch=2)), 1)

    def test_all_positive_area_overlaps_match_the_ordinary_rotated_source(self):
        for pose in (POSE, (.012, -.009, .43)):
            source = exposure(1., [SLEEVE], pose=pose)
            expected = self.fuse(replace(source, static_depth_samples=None), history=_MapHistory(.05, 7.))
            actual = self.fuse(source, history=_MapHistory(.05, 7.))
            np.testing.assert_array_equal(actual.cells == 1, expected.cells == 1)

    def test_clearing_one_source_keeps_other_ordinary_static_source(self):
        legacy = replace(exposure(.1, [LEG]), static_depth_samples=None)
        self.fuse(legacy)
        self.fuse(exposure(1., [SLEEVE]))
        self.assertEqual(world_cell(self.fuse(exposure(2., depth=FAR))), 1)
        self.assertFalse(self.history.static_depth.sources)

    def test_budget_overflow_keeps_complete_source_in_the_original_map(self):
        self.history.static_depth.MAX_POINTS = 1
        self.fuse(exposure(1., [SLEEVE, LEG]))
        self.assertFalse(self.history.static_depth.sources)
        self.assertEqual(world_cell(self.fuse(exposure(2., depth=FAR))), 1)

    def test_dense_or_ground_column_keeps_ordinary_map_representation(self):
        grid = np.ones((3, 3), dtype=np.int8)
        dynamic = np.zeros_like(grid, dtype=bool)
        dynamic[1,1] = True
        xyz = np.zeros((1, 20, 3))
        xyz[..., 0:2] = .01
        xyz[..., 2] = .70
        z = np.ones((1, 20))
        def samples():
            return sparse_static_samples(xyz, z, np.zeros_like(z, bool), grid, dynamic, (0., 0.), .05, .035, .12)
        self.assertIsNone(samples())
        xyz[0, 16:, 0] = .06
        xyz[0, 0, 2] = .04
        chosen = samples()
        self.assertEqual(chosen.counts.tolist(), [4])
        self.assertEqual(chosen.cells.tolist(), [[0, 1]])



def test_live_grid_delivery_preserves_current_hazard_and_clears_its_history(tmp_path):
    from unittest.mock import Mock
    from attue.unified_session import UnifiedNavigation
    from test_live_mapping import H, W, MOUNT as camera_mount, frame

    nav = UnifiedNavigation(Mock(), camera_mount, Mock(), tmp_path, wheel_model=Mock(), scene_archive=False)
    epoch = (1, 1)
    nav.world = Mock(epoch=epoch)
    nav.world.pose_at.return_value = POSE
    nav.routes = Mock()
    history = _MapHistory(.05)

    def observe(cap, depth, boxes):
        nav.frontend._raw_generation = 1
        nav.frontend._pending_grid = frame(cap, np.zeros((H, W), np.uint8), depth, boxes=boxes)
        nav.frontend._grid()
        near = nav.routes.submit_near_map.call_args.args[0]
        nav._deliver_depth(nav.frontend._pending_prepared)
        full = nav.routes.submit_map.call_args.args[0]
        return near, full, history.update(full, epoch, cap)

    depth = np.full((H, W), 3000, np.uint16)
    depth[120:346, 264:395] = 1600
    depth[124:129, 233:264] = 1550  # outside the left edge of the person's box
    near, full, occupied = observe(1, depth, ((.4, .18, .68, .90),))
    sample = full.static_depth_samples
    assert near.static_depth_samples is sample
    assert len(sample.points) == 3
    row, col = sample.cells[0]
    assert near.static[row, col] == full.static[row, col] == 1
    assert world_cell(occupied, sample.points[0]) == 1
    _, _, observed_again = observe(2, np.full_like(depth, 3000), ())
    assert history.static_depth.cleared == 3
    assert world_cell(observed_again, sample.points[0]) != 1
