import math
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from attue.live_handoff import CurrentView, pose_at
from attue.live_mapping import MappingResult
from attue.live_sensor import SensorBatch
from attue.live_session import Navigation


class ExposureHandoffTest(unittest.TestCase):
    def test_missing_person_mask_uses_stationary_visual_anchor_as_start_reference(self):
        nav = Navigation(Mock(),{"camera_x_m":1., "camera_y_m":0.},Mock(),".")
        pose = (.002,.0001,.0001)
        anchor = SimpleNamespace(camera_generation=1, cap=57, epoch=1, pose=pose)
        valid = SimpleNamespace(person_boxes=((.4,.2,.8,.95),))
        nav.visual = anchor
        nav.frames[(1,57)] = valid
        nav.frames[(1,66)] = SimpleNamespace(person_boxes=None)
        obs = SimpleNamespace(camera_generation=1, cap=66, epoch=1, pose=pose,
                              source="current_rgbd_visual_anchor_wheels")
        self.assertIs(nav._start_reference(obs),valid)
        obs.epoch = 2
        self.assertIsNone(nav._start_reference(obs))
        obs.epoch = 1
        obs.pose = (.003,.0001,.0001)
        self.assertIsNone(nav._start_reference(obs))
        obs.pose = pose
        nav.motion_attempted()
        self.assertIsNone(nav._start_reference(obs))

    def test_missing_person_observation_keeps_fast_grid_and_skips_only_slow_localization(self):
        mapper = Mock(error=None)
        mapper.latest.return_value = None
        nav = Navigation(Mock(),{"camera_x_m":1., "camera_y_m":0.},Mock(),".",mapper=mapper)
        nav.current = Mock()
        nav.frontend = Mock()
        def packet(cap, boxes, generation=1):
            return SimpleNamespace(camera_generation=generation, cap=cap, depth_exposure_s=cap*.033,
                                   person_boxes=boxes, prepared_layers=(object(),)*4)
        known, missing = packet(65,()),packet(66,None)
        nav.frontend.poll.return_value = SensorBatch((known, missing),(),(),())
        nav.step()
        mapper.submit.assert_called_once_with(known)
        self.assertIs(nav.frames[(1,66)],missing)
        future = packet(70,None)
        nav.frontend.poll.return_value = SensorBatch((future,),(),(),())
        nav.step()
        self.assertEqual(mapper.submit.call_count,1)
        self.assertEqual(nav.current.remember.call_count,3)
        fresh = packet(73,())
        nav.frontend.poll.return_value = SensorBatch((fresh,),(),(),())
        nav.step()
        mapper.submit.assert_called_with(fresh)
        new_generation = packet(1,None,2)
        nav.frontend.poll.return_value = SensorBatch((packet(76,()),new_generation),(),(),())
        nav.step()
        self.assertEqual(mapper.submit.call_count,2)
        self.assertIs(nav.frames[(2,1)],new_generation)

    def test_forward_and_inverse_transform_share_one_wheel_frame(self):
        integrator = Mock(return_value=((.21,-.07,.12),(0.,0.)))
        begin = (2.,3.,math.pi/2)
        end = pose_at(10.35,10.,begin,[],None,integrator)
        np.testing.assert_allclose(end,(2.07,3.21,math.pi/2+.12))
        recovered = pose_at(10.,10.35,end,[],None,integrator)
        np.testing.assert_allclose(recovered,begin)
        self.assertEqual(integrator.call_args.args[1:3],(10.,10.35))
        integrator.side_effect = ValueError("untrusted wheel samples")
        self.assertIsNone(pose_at(10.,10.35,end,[],None,integrator))

    def test_camera_change_or_old_anchor_cannot_date_a_new_view(self):
        align = Mock()
        view = CurrentView({},None,align)
        anchor = SimpleNamespace(depth_exposure_s=10.,camera_generation=2,pose=(0,0,0))
        for generation,stamp in ((3,10.1),(2,10.7),(2,9.99)):
            packet = SimpleNamespace(depth_exposure_s=stamp,camera_generation=generation)
            self.assertIsNone(view.observe(packet,anchor,[]))
        align.assert_not_called()

    def test_stationary_rebinding_preserves_deadline_and_contact_veto(self):
        nav = object.__new__(Navigation)
        anchor = SimpleNamespace(camera_generation=1, cap=3,depth_exposure_s=11.,prepared_layers=None)
        raw = np.zeros((2,2),np.int8)
        middle = SimpleNamespace(camera_generation=1,cap=4,depth_exposure_s=11.15,
                                 prepared_layers=(raw,raw,raw.astype(bool),None))
        nav.frames = {3:anchor,4:middle}
        nav.rebind_since = 11.
        nav.rebind_attempt = None
        nav.start_packet = anchor
        nav.start_area = SimpleNamespace(stamp=10.,anchor=(0,0,0),epoch=(1,1),apply=Mock(),break_epoch=Mock())
        nav.left_start = threading.Event()
        nav.wheels = [(11.,0,0,True),(11.2,0,0,True)]
        nav.current = SimpleNamespace(model=None,motion_since=Mock(return_value=((0,0,0),(0,0))))
        nav.mount = {}
        nav.planner = SimpleNamespace(body=SimpleNamespace(radius=1))
        nav.log = Mock()
        obs = MappingResult(5,1,2,100,100,11.2,11.2,11.28,(1,2,.2),None,"tracking","",15,None,None,
                            raw,raw,raw.astype(bool))
        with patch("attue.live_session.stationary_view",return_value=True):
            nav._restore_start_area(obs,middle)
        self.assertEqual(nav.start_area.stamp,10.)
        self.assertEqual(nav.start_area.anchor,obs.pose)
        nav.start_area.apply.assert_called_once()
        nav.start_area.break_epoch.assert_not_called()
        nav.rebind_since=11.
        nav.motion_attempted()
        with patch("attue.live_session.stationary_view") as check:
            nav._restore_start_area(obs,middle)
            check.assert_not_called()
        nav.start_area.break_epoch.assert_called_once()
