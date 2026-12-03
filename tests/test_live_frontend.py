import threading
import time
import unittest
from unittest.mock import Mock,patch
import numpy as np

from attue.live_frontend import LiveFrontend
import test_live_sensor


class ConcurrentInputs(unittest.TestCase):
    def setUp(self):
        self.f = test_live_sensor.LiveSensorTest()
        self.f.setUp()
        self.hub = self.f.hub

    def test_newest_person_reaches_world_mailbox_before_older_geometry_runs(self):
        from attue import live_sensor
        from attue.unified_world import UnifiedWorld
        from test_unified_execution import Axle
        for cap in range(1, 5):
            self.f.stamp = 10. + cap*.04
            self.f.frame(cap, self.f.stamp)
            self.f.person(cap, self.f.stamp)
        front = LiveFrontend(self.hub, self.hub.mount, Mock(), newest_person_first=True)
        world = UnifiedWorld(Axle())
        world.set_generation(1)
        world.update_wheels([dict(timestamp=10.+i*.04, left_rpm=0.,right_rpm=0., accepted=True)
                             for i in range(6)])
        with patch.object(live_sensor, "target_observation", wraps=live_sensor.target_observation) as measure:
            front._people()
            newest, = front.poll().people
            self.assertEqual(measure.call_count, 1)
            self.assertEqual((newest.cap, newest.pending_count), (4, 4))
            self.assertTrue(self.hub.people_ready.is_set())
            self.assertLessEqual(newest.depth_received_s, newest.metric_started_s)
            self.assertTrue(world.observe(newest))
            for cap in (3, 2, 1):
                front._people()
                older, = front.poll().people
                self.assertEqual(older.cap, cap)
                self.assertFalse(world.observe(older))
            self.assertFalse(self.hub.people_ready.is_set())

    def test_same_frame_range_correction_supersedes_inflight_projection(self):
        from attue import live_sensor
        self.f.frame(1, 10.)
        self.f.person(1, 10.)
        original = live_sensor.target_observation
        def corrected(*args, **kwargs):
            result = original(*args, **kwargs)
            self.hub.range(dict(capture_id=1, roi_timestamp=10., sampled_at=10.,
                                session_id=1, binding=3, source_bbox=test_live_sensor.BBOX,
                                longitudinal_qualified=True, distance_m=3.))
            return result
        with patch.object(live_sensor, "target_observation", side_effect=corrected):
            self.assertEqual(self.hub.take_people(newest_one=True), ())
        person, = self.hub.take_people(newest_one=True)
        self.assertEqual((person.xy, person.status), (None, "range_disagreement"))

    def test_latest_first_retains_newest_cap_when_navigation_polls_late(self):
        for cap in range(1, 31):
            self.f.stamp = 10. + cap*.01
            self.f.frame(cap, self.f.stamp)
            self.f.person(cap, self.f.stamp)
        front = LiveFrontend(self.hub, self.hub.mount, Mock(), newest_person_first=True)
        while self.hub.people_ready.is_set():
            front._people()
        caps = {p.cap for p in front.poll().people}
        self.assertEqual(caps, set(range(7, 31)))
        self.assertEqual({p.cap for p in front.peek_ready()[1]}, caps)

    def test_depth_waits_for_map_capacity_before_selecting_latest_capture(self):
        waiting, resume = threading.Event(), threading.Event()
        delivered = []
        def wait_for_slot():
            waiting.set()
            return resume.wait(2)
        front = LiveFrontend(self.hub, self.hub.mount, Mock(), clock=lambda:10.2,
                             raw_fanout=True, prepare_write_snapshot=False,
                             on_prepared_grid=delivered.append, wait_for_grid_slot=wait_for_slot)
        cells = np.zeros((160,150),np.int8)
        layers = cells,cells,np.zeros_like(cells,bool),np.empty((0,3))
        self.f.frame(1,10.)
        front._ingest()
        worker = threading.Thread(target=front._grid)
        with patch("attue.live_frontend.prepare_current", return_value=layers) as project:
            worker.start()
            try:
                self.assertTrue(waiting.wait(2))
                self.f.frame(2,10.1)
                front._ingest()
            finally:
                resume.set()
                worker.join(2)
            self.assertFalse(worker.is_alive())
            self.assertEqual([packet.cap for packet in delivered],[2])
            self.assertEqual(project.call_args.args[0].cap,2)

    def test_registered_ticket_uses_exact_pair_once_and_falls_back_on_miss(self):
        self.hub.image(1,10.,1,self.f.image)
        reader = Mock(side_effect=lambda g,t:self.hub.depth(t,g,self.f.depth,self.f.clocks(t,g)))
        self.hub.set_registered_reader(reader)
        self.hub.registered(1,10.)
        packet = self.hub.take_frame()
        self.assertEqual(packet.cap,1)
        self.assertEqual(packet.hub_ready_s,10.)
        self.hub.registered(1,10.)
        self.hub.depth(10.,1,self.f.depth,self.f.clocks(10.,1))
        self.assertIsNone(self.hub.take_frame())
        reader.assert_called_once_with(1,10.)
        self.hub.image(2,10.1,1,self.f.image)
        self.hub.set_registered_reader(lambda *_:None)
        self.hub.registered(1,10.1)
        self.assertIsNone(self.hub.take_frame())
        self.hub.depth(10.1,1,self.f.depth,self.f.clocks(10.1,1))
        self.assertEqual(self.hub.take_frame().cap,2)
        self.hub.set_registered_reader(None)
        self.hub.registered(1,10.2)
        self.assertIsNone(self.hub.take_frame())

    def test_slow_person_does_not_delay_latest_depth_or_wheel_feedback(self):
        held, release, projected = threading.Event(),threading.Event(),threading.Event()
        grid=np.zeros((160,150),np.int8)
        layers=(grid,grid.copy(),np.zeros_like(grid,bool),np.empty((0,3)))
        take = self.hub.take_people
        def delayed():
            rows=take()
            held.set()
            release.wait(3)
            return rows
        def project(*args):
            projected.set()
            return layers
        front=LiveFrontend(self.hub,self.hub.mount,Mock(),clock=lambda:10.2)
        with patch.object(self.hub,"take_people",delayed),patch("attue.live_frontend.prepare_current",project):
            self.f.frame(1,10.)
            self.f.person(1,10.)
            front.start()
            try:
                self.assertTrue(held.wait(2))
                self.assertTrue(projected.wait(2))
                self.hub.wheel(dict(timestamp=10.,left_rpm=0,right_rpm=0),accepted=True)
                frames,wheels=[],[]
                deadline=time.monotonic()+1
                while time.monotonic()<deadline and not frames:
                    batch=front.poll()
                    frames.extend(batch.frames)
                    wheels.extend(batch.wheels)
                    self.assertFalse(batch.people)
                    if not frames:
                        time.sleep(.001)
                self.assertEqual([p.cap for p in frames],[1])
                self.assertIs(frames[0].prepared_layers,layers)
                self.assertEqual(len(wheels),1)
            finally:
                release.set()
                front.close()


