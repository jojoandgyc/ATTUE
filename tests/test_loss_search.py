"""Check origin, lifetime and collision evidence for ATTUE's directed loss pivot."""
import math
import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from attue.live_planner import LivePlanner
from attue.live_sensor import LiveSensorHub
from attue.live_session import Navigation
from test_perception import MOUNT, target


class LossSearchTest(unittest.TestCase):
    def setUp(self):
        self.clock = 10.
        self.hub = LiveSensorHub(MOUNT, lambda: self.clock)
        self.hub.operator(None)
        self.cap = 0
        self.image = np.zeros((2, 2), np.uint8)
        self.grid = np.zeros((160, 150), np.int8)
        self.dynamic = np.zeros_like(self.grid, bool)
        self.planner = LivePlanner()
        self.last_seen = None

    def detector(self, stamp, center=None, **changes):
        self.cap += 1
        self.clock = stamp+.03
        self.hub.image(self.cap, stamp, 1, self.image)
        self.hub.infrared(None, stamp)
        event = target(self.cap, stamp)
        row = event["target"]
        if center is None:
            row.update(status="searching", detected=False, bbox=None, last_seen_at=self.last_seen,
                       reason="no_real_detection")
            event["candidates"] = []
        else:
            box = (center-.02, .14, center+.02, .87)
            self.last_seen = stamp
            row["bbox"] = box
            event["candidates"][0]["bbox"] = box
        row.update(changes)
        self.hub.target(row, event["candidates"])
        return self.hub.loss_search(self.clock)

    def plan(self, support, remaining=math.radians(65)):
        return self.planner.plan(self.grid, self.dynamic, origin=(-.5,-4.), resolution=.05,
            pose_odom=(0.,0.,0.), cap=self.cap, epoch=(1,1), map_stamp=self.clock-.03,
            target_odom=None, target_id=support.identity, target_stamp=support.anchor_s,
            now=self.clock, current_grid=self.grid, search=support, turn_remaining=remaining)

    def test_edge_direction_independent_of_small_inward_fluctuation(self):
        self.detector(10.,.04)
        self.detector(10.1,.05)
        search = self.detector(10.21)
        self.assertEqual((search.direction,search.anchor_s),(1,10.1))
        first = self.plan(search)
        self.assertEqual((first.action,first.distance_m,first.search_anchor),("search_left",0.,search.anchor))
        self.detector(10.4,.93)
        right = self.detector(10.5)
        self.assertEqual(self.plan(right).action,"search_right")
        self.assertLess(self.plan(right).angle_rad,0.)

    def test_centre_chooses_longer_collision_checked_sweep_or_stable_tie(self):
        self.detector(10.,.50)
        search = self.detector(10.1)
        self.assertEqual(search.direction,0)
        self.assertEqual(self.plan(search).action,"search_left")
        # This cell lies just beyond the current front-left corner; right turn is open.
        self.grid[88,31]=1
        self.assertEqual(self.plan(search).action,"search_right")
        self.detector(10.2,.55)
        self.detector(10.3,.51)
        self.assertEqual(self.detector(10.4).direction,1)

    def test_foreign_ambiguous_and_unverified_lost_sources(self):
        for overrides in ({"binding":8},{"track_id":None},{"reason":"candidate_unconfirmed"},
                          {"last_seen_at":8.},{"provisional":True},{"withdrawal_kind":"contradiction"}):
            with self.subTest(overrides=overrides):
                stamp = self.clock+.1
                self.detector(stamp,.9)
                self.assertIsNone(self.detector(stamp+.1,**overrides))
                self.assertIsNone(self.detector(stamp+.2))
        self.detector(self.clock+.1,.2,lateral_source="optical_flow")
        self.assertIsNone(self.detector(self.clock+.1))

    def test_other_excluded_people_do_not_become_search_owner(self):
        self.detector(10.,.13)
        row = dict(capture_id=2,captured_at=10.1,last_seen_at=10.,session_id=1,binding=3,
                   track_id=5,status="searching",bbox=None,detected=False,reason="candidates_excluded")
        self.hub.image(2,10.1,1,self.image)
        self.hub.infrared(None,10.1)
        other=[dict(track_id=12,bbox=(.6,.2,.8,.9),confidence=.98,ambiguous=False)]
        self.hub.target(row,other)
        self.assertEqual(self.hub.loss_search(10.12).identity,(1,3,5))
        self.hub.target(row,other,reacquire=dict(association_review=dict(active=True)))
        self.assertIsNone(self.hub.loss_search(10.12))

    def test_write_authority_reacquisition_and_camera_generation(self):
        self.detector(10.,.8)
        support=self.detector(10.2)
        plan=self.plan(support)
        self.assertIsNone(self.hub.route_interlock(self.clock,1,plan))
        self.detector(10.25,.8)
        self.assertEqual(self.hub.route_interlock(self.clock,1,plan),"loss_search_ended")
        # Reusing the previous metric observation across an entire loss episode is wrong,
        # even when the newly observed target recovered the exact same track/binding.
        old_follow=replace(plan,search_anchor=None,target_stamp=10.)
        self.assertIsNotNone(self.hub.route_interlock(self.clock,1,old_follow))
        fresh_follow=replace(old_follow,target_stamp=10.25)
        self.assertIsNone(self.hub.route_interlock(self.clock,1,fresh_follow))
        self.detector(10.35)
        self.hub.image(1,10.4,2,self.image)
        self.assertIsNone(self.hub.loss_search(10.41))
        self.assertIsNotNone(self.hub.route_interlock(10.41,1,plan))

    def test_heartbeat_and_budget_cannot_be_renewed(self):
        self.detector(10.,.1)
        support=self.detector(10.2)
        self.hub.infrared(None,10.6)
        self.assertIsNone(self.hub.loss_search(10.6))
        self.assertEqual(self.detector(12.9).anchor,support.anchor)
        self.assertLessEqual(self.plan(support=self.hub.loss_search(self.clock)).valid_until,13.)
        self.assertIsNone(self.detector(13.01))
        self.assertIsNone(self.detector(13.3))

    def test_contacts_and_nearly_completed_turn(self):
        self.detector(10.,.9)
        support=self.detector(10.1)
        self.assertEqual(self.plan(support,math.radians(1.)).reason,"search_angle_complete")
        self.grid[80,20]=1
        self.assertEqual(self.plan(support).reason,"search_sweep_blocked")
        self.grid.fill(0)
        self.dynamic[80,20]=True
        self.assertEqual(self.plan(support).reason,"search_sweep_blocked")
        self.grid.fill(-1)
        self.assertEqual(self.plan(support).reason,"no_current_depth_evidence")

    def test_stationary_epoch_bridge_needs_independent_both_wheel_coverage(self):
        self.detector(10.,.1)
        support=self.detector(10.2)
        nav=Navigation(self.hub,MOUNT,None,'.',graph=False,clock=lambda:self.clock)
        obs=SimpleNamespace(camera_generation=1,depth_exposure_s=10.3,pose=(3.,8.,.8))
        nav.epoch_start=10.15
        nav.wheels.extend(((9.98,0,0,True),(10.12,0,0,True),(10.26,0,0,True)))
        self.assertAlmostEqual(nav._search_anchor_yaw(support,obs),.8)
        nav.wheels[1]=(10.12,1,-1,True)
        self.assertIsNone(nav._search_anchor_yaw(support,obs))
        nav.wheels.clear()
        self.assertIsNone(nav._search_anchor_yaw(support,obs))


if __name__ == "__main__":
    unittest.main()
