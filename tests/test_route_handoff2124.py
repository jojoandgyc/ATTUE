"""Fresh RGB-D can consume only the remaining arc and original target evidence."""
from dataclasses import replace
from pathlib import Path
import math
import sys
import unittest

import numpy as np

from attue.live_control import Route, local_sweep
from attue.live_mapping import MappingInput, MappingResult
from attue.live_planner import LocalPlan
from attue.live_sensor import Person
from attue.route_handoff import refresh_route


class RemainingRouteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path.home() / "Desktop/rk_car_runtime_module"
        if not (root / "continuous_follow/navigation_runtime.py").is_file():
            raise unittest.SkipTest("requires the existing pure board wheel model")
        sys.path.insert(0, str(root))
        from continuous_follow.navigation_runtime import WheelModel, motion_since
        cls.model = WheelModel(.816814, 1., 1., 300)
        cls.motion_since = staticmethod(motion_since)

    def setUp(self):
        self.grid = np.zeros((160,150), np.int8)
        self.dynamic = np.zeros_like(self.grid, bool)
        self.view = MappingResult(1, 1, 1, 10000000, 10000000, 10., 10., 10.1,
            (0.,0.,0.), (0.,0.,0.), "tracking", "measured", 80, None, None,
            self.grid, self.grid.copy(), self.dynamic, origin=(-2.,-4.), resolution=.05)
        self.plan = LocalPlan("straight", 1.2, 0., ((0.,0.,0.), (1.2,0.,0.)), 1, (1,1),
            10., 10., (1,1,5), 10.25, (0.,0.,0.), "collision_checked_route")
        self.route = Route(self.plan, self.view, self.grid.copy())
        self.packet = MappingInput(7, 1, 10200000, 10200000, 10.2, 10.2,
            np.zeros((120,160),np.uint8), np.full((120,160),2200,np.uint16), {},
            (), prepared_layers=(self.grid.copy(),self.grid.copy(),self.dynamic.copy(),None))
        self.person = Person(6, 1, 10.15, 10.27, (1,1,5), (3.4,0.), "valid", (), 10.24, 10.25)
        self.wheels = [(9.95+i*.05, 0., 0., True) for i in range(9)]
        self.now = 10.30

    def refresh(self, route=None, packet=None, person="default", wheels=None):
        return refresh_route(self.route if route is None else route,
            self.packet if packet is None else packet, self.person if person == "default" else person,
            self.wheels if wheels is None else wheels, self.model, self.motion_since, self.now)

    def test_expired_geometry_gains_only_fresh_capture_deadlines_and_crops_same_arc(self):
        route = self.refresh()
        self.assertIsNotNone(route)
        self.assertEqual(route.plan.action, "straight")
        self.assertAlmostEqual(route.plan.map_stamp, 10.2)
        self.assertAlmostEqual(route.plan.target_stamp, 10.15)
        self.assertAlmostEqual(route.plan.valid_until, 10.45)
        self.assertLess(route.plan.distance_m, self.plan.distance_m)
        self.assertEqual(route.plan.angle_rad, 0.)
        self.assertEqual(self.route.plan, self.plan)

    def test_raw_only_never_renews_the_target_or_masks_new_contact(self):
        raw = self.packet.prepared_layers[0]
        raw[80,62] = 1  # Occupied cells intersect the chassis's next forward sweep.
        refreshed = self.refresh(person=None)
        self.assertAlmostEqual(refreshed.plan.target_stamp, 10.)
        self.assertAlmostEqual(refreshed.plan.valid_until, 10.35)
        self.assertEqual(local_sweep(refreshed,(0.,0.,0.),.3,0.,.15), "measured_contact")

    def test_unknown_retains_old_measured_contacts_but_new_clear_overrides_them(self):
        self.route.cells[80,62] = 1
        raw, semantic, dynamic, _ = self.packet.prepared_layers
        raw[80,62] = semantic[80,62] = -1
        refreshed = self.refresh()
        self.assertEqual(refreshed.cells[80,62], 1)
        self.assertEqual(local_sweep(refreshed,(0.,0.,0.),.3,0.,.15), "measured_contact")
        raw[80,62] = semantic[80,62] = 0
        refreshed = self.refresh()
        self.assertEqual(refreshed.cells[80,62], 0)
        self.assertIsNone(local_sweep(refreshed,(0.,0.,0.),.3,0.,.15))

    def test_void_depth_close_target_and_reversed_distance_request_hold(self):
        raw, semantic, dynamic, _ = self.packet.prepared_layers
        raw.fill(-1)
        semantic.fill(-1)
        self.assertEqual(self.refresh().plan.reason, "no_current_depth_evidence")
        raw.fill(0)
        semantic.fill(0)
        self.assertEqual(self.refresh(person=replace(self.person,xy=(2.2,0.))).plan.action,"hold")
        retreat = replace(self.plan,action="reverse",distance_m=-.4)
        self.assertEqual(self.refresh(route=Route(retreat,self.view,self.route.cells)).plan.action,"hold")

    def test_bad_owner_generation_feedback_or_epoch_cannot_refresh(self):
        for person in (replace(self.person,identity=(1,2,6)), replace(self.person,camera_generation=2),
                       replace(self.person,exposure_s=9.9), replace(self.person,published_s=10.5),
                       replace(self.person,published_s=float("nan"))):
            self.assertIsNone(self.refresh(person=person))
        for packet in (replace(self.packet,camera_generation=2),replace(self.packet,prepared_layers=None),
                       replace(self.packet,color_device_us=10210000)):
            self.assertIsNone(self.refresh(packet=packet))
        self.assertIsNone(self.refresh(wheels=[(9.9,0.,0.,True),(10.2,0.,0.,False)]))
        self.assertIsNone(self.refresh(route=Route(replace(self.plan,epoch=(1,2)),self.view,self.route.cells)))
        self.assertIsNone(self.refresh(route=Route(replace(self.plan,action="pivot_left",distance_m=0.,
                                                          angle_rad=.3),self.view,self.route.cells)))

    def test_measured_motion_consumes_length_and_deviation_cannot_borrow_old_corridor(self):
        speed = .2*60/self.model.circumference_m
        wheels = [(t,speed,speed,accepted) for t,_,_,accepted in self.wheels]
        refreshed = self.refresh(wheels=wheels)
        self.assertGreater(refreshed.plan.pose_odom[0],.03)
        self.assertLessEqual(refreshed.plan.distance_m,1.2-refreshed.plan.pose_odom[0]+1e-9)
        turning = [(t,-20.,20.,accepted) for t,_,_,accepted in self.wheels]
        self.assertIsNone(self.refresh(wheels=turning))
        self.assertIsNone(self.refresh(route=Route(replace(self.plan,target_stamp=9.9),
                                                   self.view,self.route.cells),person=None))

    def test_arc_keeps_curvature_and_opposite_target_bearing_cancels_it(self):
        arc = replace(self.plan,action="arc_left",angle_rad=.66)
        oldroute = Route(arc,self.view,self.route.cells)
        pair = self.model.wheels(.2,.11)
        wheels = [(t,*pair,accepted) for t,_,_,accepted in self.wheels]
        result = self.refresh(route=oldroute,wheels=wheels)
        self.assertEqual(result.plan.action,"arc_left")
        self.assertLess(result.plan.distance_m,1.2)
        self.assertAlmostEqual(result.plan.angle_rad/result.plan.distance_m,.55)
        opposite = replace(self.person,xy=(3.4,-1.0))
        hold = self.refresh(route=oldroute,person=opposite)
        self.assertEqual(hold.plan.action,"hold")
        self.assertEqual(hold.plan.reason,"target_direction_changed")
