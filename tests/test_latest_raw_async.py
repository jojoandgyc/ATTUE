"""Producer summaries preserve the actual closed-cell stopping sweep."""
from pathlib import Path
import math
import sys
from types import SimpleNamespace
import unittest

import numpy as np

from attue.latest_raw import PreparedGrid, _sweep, validate_latest
from attue.live_control import Route, local_sweep
from attue.live_mapping import MappingInput, MappingResult, ORIGIN
from attue.live_planner import LivePlanner
from attue.perception import GRID_SHAPE, RESOLUTION
from test_live_pipeline import LEGACY


@unittest.skipUnless((LEGACY/'continuous_follow/navigation_runtime.py').is_file(), 'board wheel model required')
class LatestRawTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(LEGACY))
        try:
            from continuous_follow.navigation_runtime import WheelModel, motion_since
        finally:
            sys.path.remove(str(LEGACY))
        cls.motion_since = staticmethod(motion_since)
        cls.model = WheelModel(.816814, 1., 1., 300)
        cls.planner = LivePlanner()
        cls.planner.warmup(ORIGIN, RESOLUTION)

    def setUp(self):
        self.grid = np.zeros(GRID_SHAPE, np.int8)
        dynamic = np.zeros_like(self.grid, bool)
        plan = self.planner.plan(self.grid, dynamic, origin=ORIGIN, resolution=RESOLUTION,
            pose_odom=(0., 0., 0.), cap=1, epoch=(1, 1), map_stamp=10., target_odom=(3.2, 0.),
            target_id=(1, 1, 1), target_stamp=10., now=10.)
        obs = MappingResult(1, 1, 1, 10000000, 10000000, 10., 10., 10.,
            (0., 0., 0.), (0., 0., 0.), 'tracking', 'fixture', 60, .1, None,
            self.grid, self.grid.copy(), dynamic)
        self.route = Route(plan, obs, self.grid.copy())
        self.wheels = [(10., 0., 0., True), (10.1, 0., 0., True), (10.2, 0., 0., True)]

    def ready(self, grid=None, static=None, dynamic=None, stamp=10.1, generation=1):
        grid = self.grid.copy() if grid is None else grid
        static = grid.copy() if static is None else static
        dynamic = np.zeros_like(grid, bool) if dynamic is None else dynamic
        us = round(stamp*1e6)
        packet = MappingInput(2, generation, us, us, stamp, stamp, None, None, {},
                              prepared_layers=(grid, static, dynamic, np.empty((0,3))))
        return PreparedGrid(packet)

    def validate(self, ready, wheels=None, now=10.2, pair=(10, 10)):
        return validate_latest(self.route, ready, self.wheels if wheels is None else wheels,
                               self.model, self.motion_since, now, pair, deceleration_rpm_s=120.)

    def test_producer_snapshot_is_independent_and_immutable(self):
        grid = self.grid.copy()
        grid[80, 65] = 1
        ready = self.ready(grid=grid)
        grid[:] = 0
        self.assertTrue(ready.occupied[80, 65])
        self.assertEqual(int(ready.integral[-1,-1]), 1)
        for a in (ready.occupied, ready.integral):
            with self.assertRaises(ValueError): a.setflags(write=True)

    def test_ready_clear_unknown_and_new_contact(self):
        self.assertIsNone(self.validate(self.ready()))
        grid = np.full(GRID_SHAPE, -1, np.int8)
        grid[0, 0] = 0
        self.assertIsNone(self.validate(self.ready(grid=grid)))
        row = math.floor(-ORIGIN[1]/RESOLUTION)
        column = math.floor((1.10-ORIGIN[0])/RESOLUTION)
        grid[row-2:row+2, column:column+3] = 1
        self.assertEqual(self.validate(self.ready(grid=grid)), 'measured_contact')

    def test_missing_depth_changed_generation_clock_and_wheel_gap_revoke(self):
        self.assertEqual(self.validate(self.ready(grid=np.full(GRID_SHAPE, -1, np.int8))),
                         'no_current_depth_evidence')
        self.assertEqual(self.validate(self.ready(generation=2)), 'owner_or_camera_changed')
        self.assertEqual(self.validate(self.ready(stamp=10.3)), 'latest_depth_stale')
        self.assertEqual(self.validate(self.ready(), now=10.5), 'latest_depth_stale')
        self.assertEqual(self.validate(self.ready(), wheels=[]), 'wheel_history_gap')
        bad = self.wheels.copy(); bad[1] = (10.1, 0., 0., False)
        self.assertEqual(self.validate(self.ready(), wheels=bad), 'wheel_history_gap')

    def test_real_rotation_cannot_borrow_the_old_straight_frame(self):
        wheels = [(10., 0., 0., True), (10.01, 20., -20., True), (10.13, 0., 0., True)]
        self.assertEqual(self.validate(self.ready(stamp=10.13), wheels=wheels, now=10.13),
                         'new_observation_requires_route')

    def test_scalar_clearance_matches_existing_sweep_across_rotations_and_boundaries(self):
        rng = np.random.default_rng(2712)
        for i in range(120):
            grid = np.where(rng.random(GRID_SHAPE) < .001, 1, 0).astype(np.int8)
            ready = self.ready(grid=grid)
            obs = SimpleNamespace(grid=grid, origin=ORIGIN, resolution=RESOLUTION)
            route = Route(None, obs, grid)
            pose = (rng.uniform(-.7, .7), rng.uniform(-.7, .7), rng.uniform(-3.1, 3.1))
            speed, turn = rng.uniform(-.4, .4), rng.uniform(-1., 1.)
            duration = rng.uniform(.11, .35)
            with self.subTest(case=i):
                self.assertEqual(_sweep(ready, pose, speed, turn, duration),
                                 local_sweep(route, pose, speed, turn, duration))
        ready = self.ready()
        obs = SimpleNamespace(grid=self.grid, origin=ORIGIN, resolution=RESOLUTION)
        self.assertEqual(_sweep(ready, (-1.9, 0., 3.14), 0., .1, .2),
                         local_sweep(Route(None, obs, self.grid), (-1.9, 0., 3.14), 0., .1, .2))


if __name__ == '__main__':
    unittest.main()
