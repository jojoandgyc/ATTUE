"""Software-only geometry tests for the same search interface the board can adopt."""
import math
import unittest

import numpy as np

from attue.planner import Footprint, Grid, Pose, body_box
from attue.exploration_route import select_route


class ExplorationRouteTest(unittest.TestCase):
    def setUp(self):
        self.body = Footprint(1.12, .15, .62)
        self.resolution = .2
        self.start = (2.1, 2.7, 0.)
        self.anchor = (7.9, 2.7)
        self.floor = np.zeros((39, 48), np.int8)
        self.floor[[0, -1], :] = 1
        self.floor[:, [0, -1]] = 1
        self.floor[:24, 21] = 1

    def select(self, cells=None, start=None, anchor=None, **kwargs):
        return select_route(self.floor if cells is None else cells, (0., 0.), self.resolution,
                            start or self.start, anchor or self.anchor, self.body, **kwargs)

    def assertEntireBodyInKnownFree(self, grid, route):
        self.assertTrue(route.poses)
        grid = Grid.from_cells(grid, self.resolution)
        for pose in route.poses:
            self.assertTrue(grid.box_clear(*body_box(Pose(*pose), self.body)), pose)

    def test_last_seen_path_goes_around_partition(self):
        route = self.select()
        self.assertEqual((route.status, route.kind), ("found", "last_seen"))
        self.assertEqual(route.goal_xy, self.anchor)
        self.assertGreater(max(p[1] for p in route.poses), 5.)
        self.assertLess(math.dist(route.poses[-1][:2], self.anchor), self.resolution)
        self.assertEntireBodyInKnownFree(self.floor, route)

    def test_unknown_boundary_is_an_observation_goal_reachable_around_corner(self):
        self.floor[:, 39:] = -1
        self.floor[:29, 21] = 1
        route = self.select(anchor=(9.1, 4.))
        self.assertEqual((route.status, route.kind), ("found", "frontier"))
        self.assertGreater(max(p[1] for p in route.poses), 6.)
        self.assertAlmostEqual(route.frontier_xy[0], 7.7)
        self.assertLess(route.goal_xy[0] + self.body.front, route.frontier_xy[0])
        self.assertEntireBodyInKnownFree(self.floor, route)

        next_route = self.select(start=route.poses[-1], anchor=(9.1, 4.),
                                 visited=(route.goal_xy,), prefer_last_seen=False)
        self.assertEqual((next_route.status, next_route.kind), ("found", "frontier"))
        self.assertGreater(math.dist(route.goal_xy, next_route.goal_xy), .45)
        self.assertEntireBodyInKnownFree(self.floor, next_route)

    def test_partition_cannot_be_crossed_and_budget_is_bounded(self):
        self.floor[:, 21] = 1
        self.floor[:, 39:] = -1
        result = self.select(anchor=(9.1, 4.))
        self.assertEqual(result.status, "unreachable")
        self.assertFalse(result.poses)
        result = self.select(anchor=(9.1, 4.), max_expansions=15)
        self.assertEqual(result.status, "search_limit")
        self.assertEqual(result.expanded, 15)

    def test_map_origin_and_start_yaw_are_respected(self):
        ox, oy = -11., 8.
        pose = (self.start[0]+ox, self.start[1]+oy, math.pi/2)
        target = self.anchor[0]+ox, self.anchor[1]+oy
        route = select_route(self.floor, (ox, oy), .2, pose, target, self.body)
        self.assertEqual(route.status, "found")
        self.assertEqual(route.poses[0], pose)
        self.assertEqual(route.goal_xy, target)
        self.assertLess(math.dist(route.poses[-1][:2], target), .2)

    def test_known_chassis_can_only_supply_internal_start_cells(self):
        self.floor[13, 11] = -1
        self.assertEqual(self.select().status, "start_blocked")
        self.assertEqual(self.select(known_current_body=True).status, "found")
        self.floor[15, 11] = -1
        self.assertEqual(self.select(known_current_body=True).status, "start_blocked")


if __name__ == "__main__":
    unittest.main()
