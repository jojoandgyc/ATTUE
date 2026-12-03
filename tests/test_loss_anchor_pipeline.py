"""Synthetic real-entry RGB/depth clocks and separate last-seen/metric captures.

The Hub, Navigation, world worker and local planner are production classes.
Only pixel layers, completed VIO pose and zero wheel samples are synthetic;
there is no field-CAP relabelling, source retimestamp, device or NPU access.
"""
import time
import unittest

import numpy as np

from attue.exploration_route import select_route
from attue.exploration_runtime import ExplorationWorker
from attue.live_mapping import MappingResult
from attue.local_odometry import LocalOdometryFrames
from attue.live_planner import MEASURED_BODY
from attue.perception import GRID_SHAPE
import test_active_search_pipeline as active
from test_perception import target


class CausalClock:
    def __init__(self):self.now=9.95
    def __call__(self):return self.now


@unittest.skipUnless((active.LEGACY/'continuous_follow/navigation_runtime.py').is_file(),
                     'uses board pure wheel model; never opens hardware')
class LossAnchorPipelineTest(unittest.TestCase):
    def fixture(self):
        f=active.ActiveSearchPipelineTest();f.setUp()
        f.clock=CausalClock()
        for owner in (f.hub,f.nav,f.ctl,f.motor):owner.clock=f.clock
        f.nav.local_odometry=LocalOdometryFrames(clock=f.clock)
        worker=ExplorationWorker(select_route,MEASURED_BODY,clock=f.clock).start()
        self.addCleanup(worker.close);self.addCleanup(f.nav.close)
        f.nav.explorer=worker
        # Independent earlier measured zero sample can bracket the first
        # metric depth; issuing any later intent does not create feedback.
        f.ctl.feedback()
        f.last_positive=None
        return f,worker

    def observation(self,f,cap,rgb_stamp,*,center=None,range_available=True,skew=.000945):
        depth_stamp=rgb_stamp+skew
        # Actual callbacks occur causally after both synthetic exposures.
        f.clock.now=rgb_stamp+.002
        self.assertGreater(f.clock(),depth_stamp)
        f.hub.image(cap,rgb_stamp,1,f.image)
        color_us=round(rgb_stamp*1e6);depth_us=color_us+round(skew*1e6)
        clocks=dict(capture_generation=1,source_monotonic=rgb_stamp,
                    color_capture_monotonic=rgb_stamp,depth_capture_monotonic=depth_stamp,
                    timestamp_source='color:global,depth:global',
                    color_device_us=color_us,depth_device_us=depth_us,
                    arrival_monotonic=f.clock())
        self.assertIsNone(f.hub.depth(rgb_stamp,1,f.depth,clocks))
        event=target(cap,rgb_stamp)
        if center is None:
            event['target'].update(detected=False,status='searching',bbox=None,
                reason='no_real_detection',last_seen_at=f.last_positive)
            event['candidates']=[]
        else:
            box=[center-.08,.2,center+.08,.8]
            event['target']['bbox']=box;event['candidates'][0]['bbox']=box
            f.last_positive=rgb_stamp
        f.hub.target(event['target'],event['candidates'])
        if center is not None and range_available:
            f.hub.range(dict(capture_id=cap,session_id=1,binding=3,
                sampled_at=rgb_stamp,roi_timestamp=rgb_stamp,source_bbox=event['target']['bbox'],
                longitudinal_qualified=True,distance_m=2.2))
        f.hub.infrared(None,f.clock())
        f.ctl.feedback()  # Memory motor remains zero: no command has run yet.
        f.mapper.result=MappingResult(cap,1,1,color_us,depth_us,rgb_stamp,depth_stamp,
            f.clock(),(0.,0.,0.),(0.,0.,0.),'tracking','estimated',60,.1,.1,
            f.grid,f.grid,np.zeros(GRID_SHAPE,bool))
        f.nav.step()
        return depth_stamp

    def consume_world_result(self,f,worker):
        deadline=time.monotonic()+5.
        while worker.latest() is None and time.monotonic()<deadline:
            time.sleep(.002)
        self.assertIsNotNone(worker.latest(),worker.error)
        f.nav.step()
        self.assertIsNotNone(f.nav.route)
        self.assertIsNotNone(f.nav.route.plan.exploration_token)
        f.ctl.tick()
        self.assertTrue(any(f.motor.pair))
        return f.nav.route.plan

    def test_same_capture_depth_skew_uses_true_pair_proof_and_keeps_rgb_loss_signature(self):
        f,worker=self.fixture()
        metric_stamp=self.observation(f,1,10.,center=.5)
        self.assertEqual(worker.anchor.cap,1)
        self.assertEqual(worker.anchor.stamp,metric_stamp)
        self.assertEqual(worker.anchor.visual_stamp,10.)
        self.assertEqual(f.hub.metric_capture_anchor(1,metric_stamp),10.)
        self.assertIsNone(f.hub.metric_capture_anchor(1,metric_stamp+.00001))
        map_stamp=self.observation(f,2,10.05)
        support=f.hub.exploration_support(f.clock())
        self.assertEqual(support.anchor,(1,10.))
        self.assertEqual(support.loss_s,10.05)
        plan=self.consume_world_result(f,worker)
        self.assertEqual(plan.target_stamp,metric_stamp)
        self.assertEqual(plan.map_stamp,map_stamp)
        self.assertEqual(plan.search_anchor,(1,10.))
        self.assertEqual(plan.authority_stamp,10.05)
        self.assertEqual(worker.anchor.visual_stamp,10.)
        self.assertIsNone(f.hub.authority()[1])
        self.assertEqual(f.hub._sighting[1:3],(1,10.))

    def test_new_visual_without_range_reuses_bounded_old_metric_with_separate_last_seen(self):
        f,worker=self.fixture()
        metric_stamp=self.observation(f,1,10.,center=.7)
        self.observation(f,2,10.05,center=.85,range_available=False)
        # A uniform unreferenced synthetic depth plane fails ownership/flank
        # proof, so CAP2 truly supplies no replacement metric coordinate.
        second=[p for p in f.nav.people.values() if p.cap==2]
        self.assertTrue(second)
        self.assertTrue(all(p.xy is None for p in second))
        self.assertEqual(worker.anchor.cap,1)
        self.assertEqual(worker.anchor.stamp,metric_stamp)
        self.observation(f,3,10.10)
        support=f.hub.exploration_support(f.clock())
        self.assertEqual(support.anchor,(2,10.05))
        self.assertEqual(support.direction,-1)
        plan=self.consume_world_result(f,worker)
        self.assertEqual(plan.target_stamp,metric_stamp)
        self.assertEqual(plan.search_anchor,(2,10.05))
        self.assertEqual(plan.authority_stamp,10.10)
        self.assertEqual(worker.anchor.cap,1)
        diagnostic=next(fields for event,fields in reversed(f.log.rows) if event=='attue_exploration')
        self.assertEqual(diagnostic['metric_cap'],1)
        self.assertEqual(diagnostic['last_seen_cap'],2)
        self.assertEqual(diagnostic['metric_rgb_source'],10.)
        self.assertAlmostEqual(diagnostic['metric_to_sighting_s'],.049055)
        self.assertIsNone(f.hub.authority()[1])
