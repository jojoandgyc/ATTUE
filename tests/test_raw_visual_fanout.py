"""Raw visual localization has its own latest slot before heavy depth work."""
from dataclasses import replace
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from attue.live_frontend import LiveFrontend
from attue import live_mapping as lm
import test_live_mapping as fixtures


class RawHub:
    def __init__(self):
        self.frame_ready=threading.Event();self.people_ready=threading.Event()
        self.lock=threading.Lock();self.packet=None;self.owners=[];self.errors=[]
    def offer(self,packet):
        with self.lock:
            self.packet=packet;self.frame_ready.set()
    def take_frame(self):
        with self.lock:
            self.owners.append(threading.current_thread().name)
            self.frame_ready.clear()
            packet,self.packet=self.packet,None
            return packet
    def take_people(self):
        self.people_ready.clear();return ()
    def take_motion(self):
        return (),()
    def execution_wheel_history(self):
        return ()
    def stop(self,reason):
        self.errors.append(reason)


def wait_until(predicate,timeout=2.):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        value=predicate()
        if value:
            return value
        threading.Event().wait(.002)
    raise AssertionError('bounded test deadline')


class RawVisualFanoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.image=cv2.GaussianBlur(np.random.default_rng(23).integers(0,256,
            (fixtures.H,fixtures.W),dtype=np.uint8),(3,3),.7)
        cls.depth=np.full(cls.image.shape,2000,np.uint16)
        grid=np.zeros(lm.pc.GRID_SHAPE,np.int8)
        cls.layers=(grid,grid.copy(),np.zeros_like(grid,bool),np.empty((0,3)))

    def test_visual_pose_updates_while_grid_worker_remains_blocked(self):
        hub=RawHub();held=threading.Event();release=threading.Event()
        front=LiveFrontend(hub,fixtures.MOUNT,Mock(),raw_fanout=True)
        worker=lm.MappingWorker(fixtures.MOUNT,visual_only=True).start()
        def raster(*args):
            held.set();release.wait(3.);return self.layers
        with patch('attue.live_frontend.prepare_current',side_effect=raster):
            front.start()
            try:
                first=fixtures.frame(1,self.image,self.depth)
                hub.offer(first)
                self.assertTrue(held.wait(2.))
                raw=wait_until(front.take_visual)
                self.assertIs(raw,first)
                self.assertIsNone(raw.prepared_layers)
                worker.submit(raw)
                wait_until(lambda:worker.latest())
                second=fixtures.frame(2,self.image,self.depth)
                hub.offer(second)
                raw=wait_until(front.take_visual)
                self.assertIs(raw,second)
                worker.submit(raw)
                result=wait_until(lambda:(worker.latest() if worker.latest() is not None
                    and worker.latest().cap==2 else None))
                self.assertEqual(result.quality,'tracking',result.reason)
                self.assertEqual(result.source,'registered_rgbd_pnp_visual_only')
                self.assertTrue((result.grid==-1).all())
                self.assertEqual(front.poll().frames,())
                self.assertEqual(set(hub.owners),{'attue-rgbd-ingest'})
                self.assertEqual(front.statistics().raw_received,2)
            finally:
                release.set();front.close();worker.close()

    def test_pending_grid_and_visual_slots_replace_without_consuming_each_other(self):
        hub=RawHub();held=threading.Event();release=threading.Event()
        front=LiveFrontend(hub,fixtures.MOUNT,Mock(),raw_fanout=True)
        def raster(*args):
            held.set();release.wait(3.);return self.layers
        with patch('attue.live_frontend.prepare_current',side_effect=raster):
            front.start()
            try:
                hub.offer(fixtures.frame(1,self.image,self.depth))
                self.assertTrue(held.wait(2.))
                for cap in (2,3):
                    hub.offer(fixtures.frame(cap,self.image,self.depth))
                    wait_until(lambda:front.statistics().raw_received==cap)
                self.assertEqual(front.take_visual().cap,3)
                self.assertIsNone(front.take_visual())
                stats=front.statistics()
                self.assertEqual(stats.raw_grid_overwritten,1)
                self.assertEqual(stats.raw_visual_overwritten,2)
                release.set()
                wait_until(lambda:front.peek_ready()[0] is not None and front.peek_ready()[0].cap==3)
                self.assertEqual([p.cap for p in front.poll().frames],[1,3])
            finally:
                release.set();front.close()

    def test_blocked_visual_publication_does_not_stop_new_current_depth(self):
        hub=RawHub();entered=threading.Event();release=threading.Event()
        published=[]
        def visual(packet):
            published.append(packet)
            if packet.cap == 1:
                entered.set()
                if not release.wait(3.):
                    raise RuntimeError('test visual mailbox remained blocked')
        front=LiveFrontend(hub,fixtures.MOUNT,Mock(),raw_fanout=True,on_visual=visual)
        with patch('attue.live_frontend.prepare_current',return_value=self.layers):
            front.start()
            try:
                first,second,third=(fixtures.frame(cap,self.image,self.depth) for cap in (1,2,3))
                hub.offer(first)
                self.assertTrue(entered.wait(2.))
                for packet in (second,third):
                    hub.offer(packet)
                    wait_until(lambda:front.peek_ready()[0] is not None
                               and front.peek_ready()[0].cap==packet.cap,timeout=.5)
                    ready=front.peek_control()[0].packet
                    self.assertEqual((ready.cap,ready.depth_exposure_s),
                                     (packet.cap,packet.depth_exposure_s))
                self.assertEqual([p.cap for p in published],[1])
                release.set()
                wait_until(lambda:len(published)==2)
                self.assertEqual(published,[first,third])
                self.assertEqual(front.statistics().raw_visual_overwritten,1)
                self.assertEqual(set(hub.owners),{'attue-rgbd-ingest'})
            finally:
                release.set();front.close()

    def test_unknown_person_mask_still_feeds_grid_but_never_fake_visual_observation(self):
        hub=RawHub();front=LiveFrontend(hub,fixtures.MOUNT,Mock(),raw_fanout=True)
        with patch('attue.live_frontend.prepare_current',return_value=self.layers):
            front.start()
            try:
                hub.offer(fixtures.frame(1,self.image,self.depth,boxes=None))
                wait_until(lambda:front.peek_ready()[0])
                self.assertIsNone(front.take_visual())
                self.assertIsNone(front.poll().frames[0].person_boxes)
            finally:
                front.close()

    def test_generation_switch_drops_old_inflight_grid_and_preserves_new_raw_slot(self):
        hub=RawHub();held=threading.Event();release=threading.Event()
        front=LiveFrontend(hub,fixtures.MOUNT,Mock(),raw_fanout=True)
        def raster(packet,*args):
            if packet.camera_generation==1:
                held.set();release.wait(3.)
            return self.layers
        with patch('attue.live_frontend.prepare_current',side_effect=raster):
            front.start()
            try:
                hub.offer(fixtures.frame(1,self.image,self.depth))
                self.assertTrue(held.wait(2.))
                hub.offer(fixtures.frame(1,self.image,self.depth,gen=2))
                wait_until(lambda:front.statistics().raw_received==2)
                self.assertEqual(front.take_visual().camera_generation,2)
                release.set()
                wait_until(lambda:front.peek_ready()[0])
                self.assertEqual(front.peek_ready()[0].camera_generation,2)
                self.assertEqual(front.statistics().stale_grid_results,1)
                self.assertEqual([p.camera_generation for p in front.poll().frames],[2])
            finally:
                release.set();front.close()

    def test_visual_only_mapper_never_projects_full_grid_or_merges_history(self):
        mapper=lm.LocalMapper(fixtures.MOUNT,visual_only=True)
        with (patch.object(lm,'_current_layers',side_effect=AssertionError('full raster in VIO')),
              patch.object(lm._StaticHistory,'merge',side_effect=AssertionError('history in VIO'))):
            first=mapper.process(fixtures.frame(1,self.image,self.depth))
            source=fixtures.frame(2,self.image,self.depth)
            result=mapper.process(source)
        self.assertIsNone(first.pose)
        self.assertEqual(result.quality,'tracking',result.reason)
        self.assertTrue((result.grid==-1).all())
        self.assertFalse(result.dynamic.any())
        self.assertIs(result.grid,result.static)
        self.assertEqual((result.color_device_us,result.depth_device_us,
            result.color_exposure_s,result.depth_exposure_s),
            (source.color_device_us,source.depth_device_us,
             source.color_exposure_s,source.depth_exposure_s))
        for array in (result.grid,result.static,result.dynamic):
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        self.assertEqual({r[0] for r in result.processing_timings},
                         {'gray_mask','visual_step','total'})


if __name__=='__main__':
    unittest.main()
