"""Local map diagnostics and completion wakeups never couple to global work."""
from dataclasses import FrozenInstanceError, replace
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from attue.live_frontend import LiveFrontend
from attue import live_mapping as lm
import test_live_mapping as fixtures
import test_live_sensor as sensor_fixtures


class LocalPipelineDiagnosticsTest(unittest.TestCase):
    def test_mapping_publication_notifier_runs_outside_condition_and_sees_result(self):
        texture=np.zeros((fixtures.H,fixtures.W),np.uint8)
        depth=np.full(texture.shape,2000,np.uint16)
        packet=fixtures.frame(1,texture,depth)
        done=threading.Event();probes=[];errors=[]
        worker=lm.MappingWorker(fixtures.MOUNT)
        def notify():
            def snapshot():
                probes.append((worker.latest(),worker.statistics()))
                done.set()
            probe=threading.Thread(target=snapshot,daemon=True)
            probe.start()
            if not done.wait(1.):
                errors.append('publication lock held during callback')
        worker.set_on_ready(notify)
        worker.start()
        try:
            self.assertTrue(worker.submit(packet))
            self.assertTrue(done.wait(2.))
            self.assertFalse(errors)
            result,stats=probes[0]
            self.assertEqual((result.cap,result.color_device_us,result.depth_device_us),
                             (packet.cap,packet.color_device_us,packet.depth_device_us))
            self.assertEqual(stats.completed,1)
            self.assertIsNone(stats.inflight)
            self.assertEqual(stats.accepted,1)
            self.assertTrue(result.processing_timings)
        finally:
            worker.close()

    def test_busy_mapper_has_one_replaceable_pending_slot_and_consistent_counters(self):
        image=np.zeros((fixtures.H,fixtures.W),np.uint8)
        depth=np.full(image.shape,2000,np.uint16)
        held=threading.Event();release=threading.Event();finished=threading.Event()
        worker=lm.MappingWorker(fixtures.MOUNT,on_ready=finished.set)
        original=worker.mapper.process
        def process(packet):
            if packet.cap==1:
                held.set();release.wait(2.)
            return original(packet)
        with patch.object(worker.mapper,'process',side_effect=process):
            worker.start()
            try:
                self.assertTrue(worker.submit(fixtures.frame(1,image,depth)))
                self.assertTrue(held.wait(2.))
                self.assertTrue(worker.submit(fixtures.frame(2,image,depth)))
                self.assertTrue(worker.submit(fixtures.frame(3,image,depth)))
                before=worker.statistics()
                self.assertEqual((before.accepted,before.completed,before.overwritten),(3,0,1))
                self.assertEqual(before.pending[:2],(1,3))
                self.assertEqual(before.inflight[:2],(1,1))
                with self.assertRaises(FrozenInstanceError):
                    before.accepted=9
                release.set()
                deadline=time.monotonic()+2.
                while time.monotonic()<deadline:
                    latest=worker.latest()
                    if latest is not None and latest.cap==3:
                        break
                    finished.wait(.01);finished.clear()
                self.assertEqual(worker.latest().cap,3)
                self.assertEqual(worker.statistics().completed,2)
                self.assertEqual(before.completed,0)
            finally:
                release.set();worker.close()

    def test_old_generation_result_cannot_notify_as_current_local_map(self):
        image=np.zeros((fixtures.H,fixtures.W),np.uint8)
        depth=np.full(image.shape,2000,np.uint16)
        held=threading.Event();release=threading.Event();published=threading.Event();seen=[]
        worker=lm.MappingWorker(fixtures.MOUNT)
        original=worker.mapper.process
        def process(packet):
            if packet.camera_generation==1:
                held.set();release.wait(2.)
            return original(packet)
        def notify():
            seen.append(worker.latest().camera_generation);published.set()
        worker.set_on_ready(notify)
        with patch.object(worker.mapper,'process',side_effect=process):
            worker.start()
            try:
                worker.submit(fixtures.frame(1,image,depth))
                self.assertTrue(held.wait(2.))
                worker.submit(fixtures.frame(1,image,depth,gen=2))
                release.set()
                self.assertTrue(published.wait(2.))
                self.assertEqual(seen,[2])
                stats=worker.statistics()
                self.assertEqual(stats.rejected_results,1)
                self.assertEqual(stats.completed,2)
            finally:
                release.set();worker.close()

    def test_shared_projection_keeps_source_clock_and_reports_real_local_phases(self):
        image=np.zeros((fixtures.H,fixtures.W),np.uint8)
        depth=np.full(image.shape,2000,np.uint16)
        source=fixtures.frame(1,image,depth)
        layers=lm.prepare_current(source,fixtures.MOUNT)
        with patch.object(lm,'_current_layers',side_effect=AssertionError('duplicate depth projection')):
            result=lm.LocalMapper(fixtures.MOUNT).process(replace(source,prepared_layers=layers))
        names={row[0] for row in result.processing_timings}
        self.assertIn('shared_layers',names)
        self.assertIn('gray_mask',names)
        self.assertIn('total',names)
        self.assertNotIn('projection',names)
        self.assertEqual((result.color_device_us,result.depth_device_us,
                          result.color_exposure_s,result.depth_exposure_s),
                         (source.color_device_us,source.depth_device_us,
                          source.color_exposure_s,source.depth_exposure_s))
        self.assertTrue(all(cpu>=0 and wall>=0 for _,cpu,wall in result.processing_timings))

    def test_frontend_phase_snapshot_is_immutable_and_does_not_consume_depth(self):
        fixture=sensor_fixtures.LiveSensorTest();fixture.setUp()
        front=LiveFrontend(fixture.hub,fixture.hub.mount,Mock(),clock=lambda:10.2)
        grid=np.zeros(lm.pc.GRID_SHAPE,np.int8)
        layers=(grid,grid.copy(),np.zeros_like(grid,bool),np.empty((0,3)))
        with patch('attue.live_frontend.prepare_current',return_value=layers):
            fixture.frame(1,10.)
            front._grid()
        snapshot=front.statistics()
        self.assertEqual((snapshot.prepared,snapshot.cap),(1,1))
        self.assertEqual({row[0] for row in snapshot.timings},
                         {'projection','contact_retention','control_summary','total'})
        with self.assertRaises(FrozenInstanceError):
            snapshot.prepared=99
        frame=front.poll().frames[0]
        self.assertEqual(frame.depth_exposure_s,
                         fixture.clocks(10.,1)['depth_capture_monotonic'])
        self.assertEqual({row[0] for row in frame.grid_timings},{'projection','contact_retention'})
        self.assertIs(frame.prepared_layers,layers)


if __name__=='__main__':
    unittest.main()
