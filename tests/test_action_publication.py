"""The real planner publication commits each source once, before writer polling."""
from dataclasses import replace
from types import SimpleNamespace
import threading
import unittest

import numpy as np

import test_action_execution as action_fixtures
from attue.continuation_worker import ContinuationResult
from attue.evidence_retention import ContactRetention
from attue.latest_raw import PreparedGrid
from attue.live_control import Executor, Route
from attue.live_mapping import ORIGIN
from attue.live_sensor import LiveSensorHub
from attue.live_session import Navigation
from attue.perception import GRID_SHAPE, RESOLUTION
from test_action_execution import Clock, Intent, Log, Model, Motor
from test_perception import MOUNT


class ActionPublicationTest(unittest.TestCase):
    def setUp(self):
        self.clock=Clock()
        self.log=Log()
        self.hub=LiveSensorHub(MOUNT,self.clock)
        self.hub.generation=1
        self.hub._execution_identity=(7,1,2)
        self.hub._target_head=(1,10.,(7,1,2))
        self.hub.operator(None)
        self.hub.infrared(None,10.)
        self.nav=Navigation(self.hub,MOUNT,self.log,'.',mapper=False,graph=False,clock=self.clock)
        self.nav.epoch=(1,1)
        self.motor=Motor()
        self.model=Model()
        cfg=SimpleNamespace(max_rpm=80,acceleration_rpm_s=80,deceleration_rpm_s=120)
        self.ctl=Executor(self.motor,self.model,cfg,self.nav,self.log,threading.Event(),
                          Intent,None,clock=self.clock)
        self.motor.guard=self.ctl.guard
        self.ctl.history.append((10.,0.,0.,True))
        route_factory=action_fixtures.ActionExecutionTest()
        route_factory.clock=self.clock
        self.route=route_factory.route(distance=.01)

    def until(self,stamp):
        last=self.ctl.history[-1][0]
        while last+.05<stamp-1e-9:
            last=round(last+.05,8)
            self.ctl.history.append((last,0.,0.,True))
        if self.ctl.history[-1][0]<stamp:
            self.ctl.history.append((stamp,0.,0.,True))
        self.clock.now=stamp
        self.hub.infrared(None,stamp)

    def completed(self,route,stamp):
        result=ContinuationResult((0,0,1,route.plan.cap,route.plan.map_stamp,None),
            self.nav._publication,route,stamp-.01,stamp)
        self.nav._continuations=SimpleNamespace(latest=lambda:result)
        return result

    def assert_original_budget_elapsed(self):
        self.until(10.9)
        candidate,hazard=self.nav.execution_read(self.clock())
        self.assertIsNone(hazard)
        self.assertEqual(candidate.accepted_at,10.)
        self.assertEqual(candidate.plan.map_stamp,10.)
        self.assertEqual(candidate.plan.target_stamp,10.)
        self.assertEqual(candidate.plan.valid_until,10.25)
        self.ctl.tick()
        self.assertEqual(self.ctl.last_pair,(0,0))
        self.assertIsNone(self.ctl.execution)
        self.assertFalse(any(kind=='attue_execution_admitted' for kind,_ in self.log.rows))

    def test_repeated_publish_before_first_writer_tick_preserves_first_real_handoff(self):
        self.nav._publish(self.route)
        first,_=self.nav.execution_read(self.clock())
        self.assertEqual(first.accepted_at,10.)
        self.until(10.2)
        self.nav._publish(self.route)
        self.assert_original_budget_elapsed()

    def test_later_worker_completion_of_same_candidate_does_not_replace_earlier_commit(self):
        self.nav._publish(self.route)
        self.until(10.2)
        self.completed(self.route,10.2)
        self.assert_original_budget_elapsed()

    def test_worker_handoff_is_its_real_completion_not_later_reader_time(self):
        self.nav._publish(replace(self.route,plan=replace(self.route.plan,distance_m=1.2)))
        proposed=replace(self.route,plan=replace(self.route.plan,cap=2,distance_m=1.2))
        self.until(10.249)
        self.completed(proposed,10.249)
        self.until(10.3)
        self.ctl.tick()
        self.assertGreater(min(self.ctl.last_pair),0)
        self.assertEqual(self.ctl.execution.admitted_at,10.249)
        self.assertEqual(self.ctl.execution.route.plan.valid_until,10.25)

    def test_ordinary_pending_publications_cannot_clear_a_hard_navigation_block(self):
        self.nav._publish(self.route)
        self.nav._publish(None,'wheel_history_gap')
        for reason in ('waiting_for_visual_anchor','waiting_for_metric_target','ordinary_no_result'):
            self.nav._publish(None,reason)
            self.assertEqual(self.nav.execution_read(self.clock()),(None,'wheel_history_gap'))

    def test_same_capture_unknown_route_cannot_hide_a_retained_measured_contact(self):
        retention=ContactRetention()
        dynamic=np.zeros(GRID_SHAPE,bool)
        def packet(cap,stamp,grid):
            return SimpleNamespace(cap=cap,camera_generation=1,
                color_device_us=round(stamp*1e6),depth_device_us=round(stamp*1e6),
                color_exposure_s=stamp,depth_exposure_s=stamp,
                prepared_layers=(grid,grid.copy(),dynamic,np.empty((0,3))))
        measured=np.zeros(GRID_SHAPE,np.int8)
        measured[78:82,32:35]=1
        self.until(10.05)
        retention.update(packet(2,10.05,measured),self.ctl.history,self.model)
        partial=np.zeros(GRID_SHAPE,np.int8)
        partial[78:82,32:35]=-1
        self.until(10.1)
        current=packet(3,10.1,partial)
        occupied,unresolved=retention.update(current,self.ctl.history,self.model)
        ready=PreparedGrid(current,occupied=occupied,unresolved_contact=unresolved)
        self.assertTrue(ready.occupied[80,33])
        self.assertEqual(current.prepared_layers[0][80,33],-1)
        self.assertTrue((partial>=0).any())
        self.assertFalse(unresolved)
        # The actual planner accepts the partial unknown area per the product
        # policy. It does not receive invented all-unknown driving permission.
        plan=self.nav.planner.plan(partial,dynamic,origin=ORIGIN,resolution=RESOLUTION,
            pose_odom=(0.,0.,0.),cap=3,epoch=(1,1),map_stamp=10.1,
            target_odom=(2.8,0.),target_id=(7,1,2),target_stamp=10.1,now=10.1,
            target_epoch=(1,1),current_grid=partial)
        self.assertNotEqual(plan.action,'hold')
        view=SimpleNamespace(camera_generation=1,grid=partial,origin=ORIGIN,resolution=RESOLUTION)
        self.nav.current=SimpleNamespace(model=self.model)
        self.nav.frontend=SimpleNamespace(peek_control=lambda:(ready,()))
        self.nav._publish(Route(plan,view,partial))
        candidate,hazard=self.nav.execution_read(self.clock())
        self.assertIsNone(hazard)
        self.assertEqual(candidate.plan.map_stamp,current.depth_exposure_s)
        self.ctl.tick()
        self.assertEqual(self.ctl.last_pair,(0,0))
        self.assertEqual(self.motor.registers,[])
        self.assertTrue(all(intent.stop for intent in self.motor.commands))


if __name__=='__main__':
    unittest.main()
