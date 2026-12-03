"""Exercise the real publication contract without opening any devices."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from attue.live_sensor import LiveSensorHub, SensorSession
from test_perception import BBOX, H, MOUNT, W, binding, target


class LiveSensorTest(unittest.TestCase):
    def setUp(self):
        self.stamp = 10.
        self.hub = LiveSensorHub(MOUNT, lambda: self.stamp)
        self.hub.calibration(binding())
        self.image = np.zeros((H,W,3),np.uint8)
        self.depth = np.full((H,W),3400,np.uint16)
        self.depth[21:99,88:148] = 1500

    def clocks(self, stamp, gen):
        return dict(capture_generation=gen,source_monotonic=stamp,color_capture_monotonic=stamp,
                    timestamp_source="color:global,depth:global",
                    depth_capture_monotonic=stamp+.0002,color_device_us=round(stamp*1e6),
                    depth_device_us=round(stamp*1e6)+200)

    def frame(self, cap, t, gen=1):
        self.hub.depth(t, gen, self.depth, self.clocks(t,gen))
        self.hub.image(cap, t, gen, self.image)

    def person(self, cap, t, *, ambiguous=False):
        evt=target(cap,t,ambiguous=ambiguous)
        self.hub.target(evt["target"],evt["candidates"])

    def test_late_target_projects_original_frame_and_never_replays_map(self):
        self.frame(1,10.)
        packet=self.hub.poll()
        self.assertEqual(packet.frames[0].cap,1)
        self.assertIsNone(packet.frames[0].person_boxes)
        self.stamp=10.18
        self.frame(6,10.17)
        self.person(1,10.)
        result=self.hub.poll()
        p=result.people[0]
        self.assertEqual((p.cap,p.identity,p.status),(1,(1,3,5),"valid"))
        self.assertGreater(p.xy[0],1.4)
        self.assertEqual(p.published_s,10.18)
        self.assertEqual(result.frames[0].cap,6)
        self.assertEqual(result.frames[0].person_boxes,(tuple(BBOX),))
        self.assertEqual(self.hub.poll().frames,())

    def test_late_range_revises_original_cap_without_reapplying_image(self):
        self.depth[:]=1500   # uniform depth: torso alone cannot identify foreground
        self.frame(1,10.)
        self.person(1,10.)
        self.assertIsNone(self.hub.poll().people[0].xy)
        obs=dict(capture_id=1,roi_timestamp=10.,sampled_at=10.,session_id=1,binding=3,
                 source_bbox=BBOX,longitudinal_qualified=True,distance_m=1.5)
        self.hub.range(dict(obs,sampled_at=10.02))
        self.assertEqual(self.hub.poll().people,())
        self.hub.range(obs)
        batch=self.hub.poll()
        self.assertIsNotNone(batch.people[0].xy)
        self.assertFalse(batch.frames)

    def test_ir_staleness_gesture_and_identity_invalidate(self):
        self.frame(1,10.)
        self.person(1,10.)
        self.hub.operator(None)
        self.hub.infrared(None,10.)
        self.assertIsNone(self.hub.interlock(10.1))
        self.assertEqual(self.hub.interlock(10.16),"ir_stale")
        self.hub.infrared("front_ir",10.15)
        self.assertEqual(self.hub.interlock(10.16),"front_ir")
        self.hub.operator("gesture_paused")
        self.assertEqual(self.hub.interlock(10.16),"gesture_paused")
        self.hub.operator(None)
        self.hub.infrared(None,10.16)
        self.frame(2,10.1)
        self.person(2,10.1,ambiguous=True)
        self.assertEqual(self.hub.interlock(10.16),"identity_unconfirmed")
        self.assertIsNone(self.hub.poll().people[-1].xy)
        self.hub.stop("requested")
        self.assertEqual(self.hub.interlock(),"requested")

    def test_late_range_reuses_only_the_same_detections_pixels(self):
        from attue import perception

        self.frame(1, 10.)
        self.person(1, 10.)
        reference = dict(capture_id=1, roi_timestamp=10., sampled_at=10., session_id=1,
                         binding=3, source_bbox=BBOX, longitudinal_qualified=True, distance_m=1.5)
        with patch.object(perception, "_measure_torso", wraps=perception._measure_torso) as sample:
            first, = self.hub.take_people()
            self.assertEqual(first.status, "valid")
            self.stamp = 10.18
            self.hub.range(reference)
            agreed, = self.hub.take_people()
            self.assertEqual((agreed.status, agreed.xy, agreed.exposure_s),
                             ("valid", first.xy, first.exposure_s))
            self.assertEqual(agreed.range_received_s, self.stamp)
            self.hub.range(dict(reference, distance_m=3.))
            contradicted, = self.hub.take_people()
            self.assertEqual((contradicted.status, contradicted.xy), ("range_disagreement", None))
            self.assertEqual(sample.call_count, 1)

            self.person(1, 10., ambiguous=True)
            withdrawn, = self.hub.take_people()
            self.assertIsNone(withdrawn.xy)
            self.assertEqual(sample.call_count, 1)
            self.person(1, 10.)
            self.assertEqual(self.hub.take_people()[0].status, "range_disagreement")
            self.assertEqual(sample.call_count, 2)
            self.frame(2, 10.2)
            self.person(2, 10.2)
            self.assertEqual(self.hub.take_people()[0].status, "valid")
            self.assertEqual(sample.call_count, 3)

    def test_current_track_publishes_exact_geometry_while_appearance_review_is_pending(self):
        self.frame(1,10.)
        self.person(1,10.)
        self.hub.poll()
        self.hub.operator(None)
        self.hub.infrared(None,10.)
        self.stamp = 10.1
        self.frame(2,self.stamp)
        event = target(2,self.stamp)
        event["target"].update(provisional=True, appearance_status="unknown")
        event["candidates"][0].update(previous_seen_at=10., previous_bbox=BBOX)

        self.assertTrue(self.hub.target(event["target"], event["candidates"], {"pending":True},
                                        early_generation=1))
        person, = self.hub.take_people()
        self.assertEqual((person.cap,person.identity,person.status),(2,(1,3,5),"valid"))
        self.assertEqual((person.exposure_s,person.detector_received_s),(10.1002,10.1))
        self.assertIsNone(self.hub.interlock())

        self.stamp = 10.14
        final_people = [dict(event['candidates'][0], hits=3, distance_m=1.8)]
        self.assertTrue(self.hub.target(event['target'], final_people, {'pending':True}))
        self.assertFalse(self.hub.take_people())
        self.assertIsNone(self.hub.interlock())

        self.stamp = 10.2
        self.frame(3,self.stamp)
        rejected = target(3,self.stamp)
        rejected["target"].update(appearance_status="contradicted")
        self.assertFalse(self.hub.target(rejected["target"], rejected["candidates"], early_generation=1))
        self.hub.target(rejected["target"], rejected["candidates"])
        self.hub.infrared(None,self.stamp)
        self.assertEqual(self.hub.interlock(),"identity_unconfirmed")
        self.assertFalse(self.hub.target(event["target"], event["candidates"], early_generation=1))

    def test_pending_review_cannot_adopt_new_owner_or_disconnected_or_ambiguous_box(self):
        self.frame(1,10.)
        self.person(1,10.)
        self.hub.poll()
        self.hub.operator(None)
        self.stamp = 10.1
        self.frame(2,self.stamp)
        for target_override, candidate_override, review in (
                ({"binding":4},{},{}),
                ({},{"previous_seen_at":9.9},{}),
                ({},{"ambiguous":True},{}),
                ({},{},{"crossing_owner":{"held":True}}),
                ({},{},{"color_conflict":True})):
            event = target(2,self.stamp)
            event["target"].update(provisional=True, **target_override)
            event["candidates"][0].update(dict(previous_seen_at=10.,previous_bbox=BBOX) | candidate_override)
            self.assertFalse(self.hub.target(event["target"],event["candidates"],reacquire=review,
                                             early_generation=1))
        self.assertEqual(self.hub.authority(),(1,(1,3,5)))
        self.assertEqual(self.hub.take_people(),())

    def test_generation_reset_discards_old_input_and_imu(self):
        self.frame(1,10.)
        self.hub.imu(1,"gyro",9,10000000,10.,"system",10.01,(.1,.2,.3))
        self.frame(2,10.05,gen=2)
        self.person(1,10.)
        self.hub.imu(1,"gyro",9,10000500,10.05,"system",10.06,(1,2,3))
        self.hub.imu(2,"gyro",10,10050000,10.05,"system",10.06,(.2,.3,.4))
        self.hub.imu(2,"accel",10,10050000,10.05,"system",10.06,(0.,0.,9.8))
        self.hub.wheel(dict(timestamp=10.04,left_rpm=-2,right_rpm=3),accepted=False)
        b=self.hub.poll()
        self.assertEqual(b.frames[0].camera_generation,2)
        self.assertEqual(b.frames[0].gyro_samples,((10050000,.2,.3,.4),))
        self.assertEqual(len(b.imu),2)
        self.assertEqual(b.wheels[0]["left_rpm"],-2)
        self.assertFalse(b.wheels[0]["accepted"])
        self.assertFalse(b.people)

    def test_source_mismatch_never_publishes_registered_depth(self):
        self.hub.image(1,10.,1,self.image)
        self.hub.depth(10.,1,self.depth,self.clocks(10.0001,1))
        self.hub.depth(10.,1,self.depth,self.clocks(10.,2))
        self.hub.depth(10.,1,self.depth,dict(self.clocks(10.,1),timestamp_source="color:arrival,depth:arrival"))
        self.assertFalse(self.hub.poll().frames)

    def test_registered_device_pair_uses_older_host_fit_for_map_and_delayed_person(self):
        for cap, delta_us, late_color in ((14,167,False),(15,171,True),(16,-174,True)):
            with self.subTest(cap=cap):
                stamp=self.stamp=10.+cap/30
                raw_color=stamp+.003 if late_color else stamp
                raw_depth=stamp if late_color else stamp+.003
                t=self.clocks(stamp,1)
                t.update(color_capture_monotonic=raw_color,depth_capture_monotonic=raw_depth,arrival_monotonic=stamp+.010,
                         depth_device_us=t["color_device_us"]+delta_us)
                self.hub.image(cap,stamp,1,self.image)
                note=self.hub.depth(stamp,1,self.depth,t)
                self.assertEqual((note["decision"],note["capture_id"]),("aligned_device_pair",cap))
                self.person(cap,stamp)
                batch=self.hub.poll()
                f=batch.frames[0]
                self.assertAlmostEqual(f.depth_exposure_s-f.color_exposure_s,delta_us*1e-6,places=9)
                self.assertLessEqual(f.color_exposure_s,raw_color+1e-12)
                self.assertLessEqual(f.depth_exposure_s,raw_depth+1e-12)
                self.assertEqual(batch.people[0].exposure_s,f.depth_exposure_s)
                self.assertIsNotNone(batch.people[0].xy)

    def test_implausible_pairs_do_not_feed_map_or_metric_target_and_next_frame_recovers(self):
        for cap,delta_us,raw_gap,domain,reason in (
                (1,5001,.005,"color:global,depth:global","physical_pair_skew"),
                (2,170,.022,"color:global,depth:global","inconsistent_host_clocks"),
                (3,170,.003,"color:system,depth:global","inconsistent_host_clocks")):
            stamp=self.stamp=10.+cap/30
            self.hub.image(cap,stamp,1,self.image)
            t=self.clocks(stamp,1)
            t.update(depth_capture_monotonic=stamp+raw_gap,arrival_monotonic=stamp+.030,
                     depth_device_us=t["color_device_us"]+delta_us,timestamp_source=domain)
            self.assertEqual(self.hub.depth(stamp,1,self.depth,t)["decision"],reason)
            self.person(cap,stamp)
            batch=self.hub.poll()
            self.assertFalse(batch.frames)
            self.assertIsNone(batch.people[0].xy)
        self.frame(4,10.2)
        self.assertEqual(self.hub.poll().frames[0].cap,4)

    def test_session_default_fails_before_start_without_existing_module(self):
        with TemporaryDirectory() as temp:
            session=SensorSession(Path(temp),None,None,self.hub)
            with self.assertRaisesRegex(ValueError,"root unavailable"):
                session.start()
            session.close()


if __name__=="__main__":
    unittest.main()

