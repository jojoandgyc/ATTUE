"""Raw VIO may lead depth computation; only real grids reach local planning."""
from dataclasses import replace
import threading
from types import SimpleNamespace
import unittest

import numpy as np

from attue.action_execution import motion_from_feedback
from attue.live_mapping import MappingInput, MappingResult, ORIGIN
from attue.live_sensor import LiveSensorHub, Person, SensorBatch
from attue.live_session import Navigation
from attue.perception import GRID_SHAPE
from test_action_execution import Clock, Log, Model
from test_live_pipeline import DelayedMapper
from test_perception import W,H,MOUNT,binding


class Frontend:
    raw_fanout=True
    def __init__(self):
        self.updated=threading.Event();self.raw=None
        self.batch=SensorBatch((),(),(),());self.prepared=None
    def take_visual(self):
        value,self.raw=self.raw,None;return value
    def poll(self):
        value,self.batch=self.batch,SensorBatch((),(),(),());return value
    def take_people(self):return ()
    def peek_ready(self):return self.prepared,()
    def close(self):pass


class VisualGridJoinTest(unittest.TestCase):
    def setup(self, *, current=True):
        c=Clock();c.now=10.05
        hub=LiveSensorHub(MOUNT,c);hub.generation=1
        hub._target_head=(1,10.05,(1,2,3));hub._execution_identity=(1,2,3)
        hub.operator(None);hub.infrared(None,c())
        mapper=DelayedMapper();front=Frontend()
        def motion(rows,start,end,model,**kw):return motion_from_feedback(rows,start,end,model)
        nav=Navigation(hub,MOUNT,Log(),'.',mapper=mapper,graph=False,clock=c,
            start_clear_m=1.4,wheel_model=Model() if current else None,
            motion_since=motion if current else None)
        nav.frontend=front
        return c,hub,mapper,front,nav

    def packet(self,cap=1,stamp=10.05,prepared=False):
        layers=None
        if prepared:
            grid=np.zeros(GRID_SHAPE,np.int8)
            layers=grid,grid.copy(),np.zeros(GRID_SHAPE,bool),np.empty((0,3))
        return MappingInput(cap,1,round(stamp*1e6),round(stamp*1e6),stamp,stamp,
            np.zeros((H,W),np.uint8),np.full((H,W),2000,np.uint16),binding(),(),
            prepared_layers=layers)

    def visual(self,packet):
        unknown=np.full(GRID_SHAPE,-1,np.int8)
        return MappingResult(packet.cap,1,1,packet.color_device_us,packet.depth_device_us,
            packet.color_exposure_s,packet.depth_exposure_s,packet.depth_exposure_s,
            (0.,0.,0.),(0.,0.,0.),'tracking','synthetic_raw_vio',40,.1,.1,
            unknown,unknown.copy(),np.zeros(GRID_SHAPE,bool),source='registered_rgbd_pnp_visual_only')

    def test_placeholder_cannot_arm_operator_start_area_even_without_current_view_adapter(self):
        c,hub,mapper,front,nav=self.setup(current=False)
        raw=self.packet();front.raw=raw;mapper.result=self.visual(raw)
        person=Person(1,1,10.05,10.05,(1,2,3),(3.2,0.),'bound',(),10.05,10.05)
        front.batch=SensorBatch((),(person,),(),())
        nav.step()
        self.assertEqual(mapper.pending,1)
        self.assertEqual(nav.reason,'waiting_for_current_depth')
        self.assertIsNone(nav.start_area.anchor)
        self.assertIsNone(nav.route)

    def test_same_capture_grid_replaces_placeholder_at_its_actual_source_time(self):
        c,hub,mapper,front,nav=self.setup()
        raw=self.packet();front.raw=raw;mapper.result=self.visual(raw)
        nav.step();self.assertIsNone(nav.observation)
        ready=self.packet(prepared=True);front.prepared=ready
        front.batch=SensorBatch((ready,),(),(),())
        nav.step()
        self.assertEqual(nav.observation.cap,1)
        self.assertEqual(nav.observation.depth_exposure_s,10.05)
        self.assertEqual(nav.observation.source,'current_rgbd_visual_anchor_wheels')
        self.assertTrue((nav.observation.grid==0).all())
        self.assertTrue((mapper.result.grid==-1).all())

    def test_newer_raw_vio_uses_supported_older_anchor_for_completed_depth_not_future_pose(self):
        c,hub,mapper,front,nav=self.setup()
        raw=self.packet();front.raw=raw;mapper.result=self.visual(raw);nav.step()
        c.now=10.1;hub.infrared(None,c())
        newer=self.packet(2,10.1);front.raw=newer;mapper.result=self.visual(newer)
        ready=self.packet(prepared=True);front.prepared=ready
        front.batch=SensorBatch((ready,),(),(),())
        nav.step()
        self.assertEqual(nav.visual.cap,2)
        self.assertEqual(nav.observation.cap,1)
        self.assertEqual(nav.observation.depth_exposure_s,10.05)
        self.assertEqual(nav.observation.pose,(0.,0.,0.))
        self.assertFalse((nav.observation.grid==-1).all())
        view = next(row for event,row in nav.log.rows if event == "attue_control_view")
        self.assertEqual((view["visual_anchor_cap"],view["latest_visual_cap"]), (1,2))
        self.assertEqual((view["visual_anchor_exposure"],view["latest_visual_exposure"]), (10.05,10.1))

    def test_first_real_grid_after_new_epoch_pose_can_publish_without_old_reset_poll_barrier(self):
        c,hub,mapper,front,nav=self.setup()
        raw=self.packet();front.raw=raw;mapper.result=self.visual(raw);nav.step()
        c.now=10.15;hub.infrared(None,c())
        reset=self.packet(2,10.15);front.raw=reset
        mapper.result=replace(self.visual(reset),epoch=2,pose=None,color_pose=None,quality='initializing')
        nav.step();self.assertEqual(nav.localization_reset_at(),10.15)
        c.now=10.2;hub.infrared(None,c())
        fresh=self.packet(3,10.2);front.raw=fresh
        mapper.result=replace(self.visual(fresh),epoch=2)
        nav.step();self.assertEqual(nav.reason,'waiting_for_current_depth')
        ready=self.packet(3,10.2,prepared=True);front.prepared=ready
        person=Person(3,1,10.2,10.2,(1,2,3),(3.2,0.),'bound',(),10.2,10.2)
        hub._target_head=(3,10.2,(1,2,3))
        front.batch=SensorBatch((ready,),(person,),(),())
        nav.step()
        route,hazard=nav.execution_read(c())
        self.assertIsNone(hazard)
        self.assertEqual(route.plan.action,'straight')
        self.assertEqual(route.plan.epoch,(1,2))
        self.assertEqual(route.plan.map_stamp,10.2)
        self.assertEqual(route.accepted_at,10.2)
        self.assertEqual(route.plan.valid_until,10.45)


if __name__=='__main__':unittest.main()
