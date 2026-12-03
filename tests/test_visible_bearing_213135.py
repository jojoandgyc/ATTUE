"""Exact visible direction authority and original RGB records without device access."""
import csv
import json
from pathlib import Path
import unittest

import cv2
import numpy as np

from attue.live_sensor import LiveSensorHub, VisibleBearing
from test_perception import H, MOUNT, W, binding, target


OWNER = (1, 3, 5)
RIGHT = (.55, .1, .85, .9)
LEFT = (.15, .1, .45, .9)
EDGE = (.72, .1, 1., .9)


class VisibleBearingTest(unittest.TestCase):
    def setUp(self):
        self.now = 10.02
        self.hub = LiveSensorHub(MOUNT, lambda: self.now)
        self.hub.calibration(binding())
        self.hub.operator(None)
        self.image = np.zeros((H,W,3),np.uint8)

    def detector(self, cap, stamp, box, *, gen=1, image=True, owner=OWNER, **values):
        row = target(cap,stamp)
        row["target"].update(zip(("session_id","binding","track_id"),owner))
        row["target"].update(bbox=box, **values)
        row["candidates"][0].update(bbox=box, track_id=owner[2])
        self.hub.image(cap,stamp,gen,self.image if image else None)
        self.callback(row)
        return row

    def callback(self, row):
        self.hub.infrared(None,self.now)
        self.hub.target(row["target"],row["candidates"],row.get("correction"),row.get("reacquire"))

    def test_exact_direction_publishes_before_metric_and_keeps_exposure(self):
        row = self.detector(1,10.,RIGHT)
        direction, reason = self.hub.visible_bearing_status()
        self.assertIsNone(reason)
        self.assertIsInstance(direction,VisibleBearing)
        self.assertEqual((direction.cap,direction.camera_generation,direction.identity), (1,1,OWNER))
        self.assertEqual((direction.exposure_s,direction.received_s), (10.,10.02))
        self.assertAlmostEqual(direction.error_ratio,.20)
        self.assertIsNone(self.hub.bearing_interlock(None,direction))
        self.assertIsNone(self.hub.take_people()[0].xy)
        self.now = 10.16
        self.hub.range(dict(capture_id=1, roi_timestamp=10., sampled_at=10.,
                            session_id=1,binding=3,source_bbox=RIGHT,
                            distance_m=1.5,longitudinal_qualified=False))
        self.callback(row)
        self.assertIs(self.hub.visible_bearing(),direction)
        for when, expected in ((10.346,None),(10.351,"alignment_bearing_stale")):
            self.now = when
            self.hub.infrared(None,when)
            self.assertEqual(self.hub.bearing_interlock(None,direction),expected)

    def test_exact_color_clock_does_not_change_the_detector_join_key(self):
        row = target(1,10.)
        self.hub.image(1,10.,1,self.image,color_exposure_s=10.004)
        self.callback(row)
        bearing = self.hub.visible_bearing()
        self.assertEqual((bearing.cap,bearing.exposure_s,bearing.received_s), (1,10.004,10.02))
        self.now = 10.13
        self.hub.image(2,10.1,1,self.image,color_exposure_s=10.4)
        self.callback(target(2,10.1))
        self.assertEqual(self.hub.visible_bearing().exposure_s,10.1)

    def test_new_same_owner_updates_direction_and_late_result_cannot_replace_it(self):
        first = self.detector(1,10.,RIGHT)
        old = self.hub.visible_bearing()
        self.now = 10.13
        self.detector(2,10.1,LEFT,appearance_status="uncertain")
        current = self.hub.visible_bearing()
        self.assertEqual((current.cap,current.identity),(2,OWNER))
        self.assertAlmostEqual(current.error_ratio,-.20)
        self.assertEqual(self.hub.bearing_interlock(None,old),"alignment_bearing_superseded")
        self.callback(first)
        self.assertIs(self.hub.visible_bearing(),current)
        self.detector(3,10.08,RIGHT)
        self.assertIs(self.hub.visible_bearing(),current)

    def test_metadata_missing_frame_provisional_optical_prediction_and_crossing_withdraw(self):
        for operation in ("metadata_only", "provisional", "optical", "crossing", "overlap"):
            with self.subTest(operation=operation):
                self.setUp()
                self.detector(1,10.,RIGHT)
                first = self.hub.visible_bearing()
                self.now = 10.12
                row = target(2,10.1)
                frame = self.image if operation != "metadata_only" else None
                self.hub.image(2,10.1,1,frame)
                if operation == "provisional":
                    row["target"]["provisional"] = True
                if operation == "optical":
                    row["target"]["lateral_source"] = "optical_flow"
                if operation == "crossing":
                    row["reacquire"] = {"crossing_owner":{"held":True}}
                if operation == "overlap":
                    row["candidates"].append(dict(track_id=8,bbox=row["target"]["bbox"],ambiguous=False))
                self.callback(row)
                self.assertIsNone(self.hub.visible_bearing())
                self.assertEqual(self.hub.bearing_interlock(None,first),"alignment_bearing_unavailable")

    def test_same_frame_contradiction_can_revoke_but_cannot_be_reversed_by_replay(self):
        original = self.detector(1,10.,RIGHT)
        first = self.hub.visible_bearing()
        contrary = {**original, "target":{**original["target"],"appearance_status":"contradicted"}}
        self.callback(contrary)
        self.assertIsNone(self.hub.visible_bearing())
        self.callback(original)
        self.assertEqual(self.hub.bearing_interlock(None,first),"alignment_bearing_unavailable")
        self.now = 10.12
        self.detector(2,10.1,RIGHT,owner=(1,4,6),appearance_status="unknown")
        self.assertIsNone(self.hub.visible_bearing())
        self.now = 10.16
        self.detector(3,10.14,LEFT,owner=(1,4,6))
        self.assertEqual(self.hub.bearing_interlock(None,first),"owner_or_camera_changed")

    def test_edge_needs_existing_owner_continuity_and_range_does_not_erase_direction(self):
        self.detector(1,10.,EDGE)
        self.assertIsNone(self.hub.visible_bearing())
        self.now = 10.07
        self.detector(2,10.05,RIGHT)
        self.now = 10.12
        event = self.detector(3,10.10,EDGE)
        direction = self.hub.visible_bearing()
        self.assertAlmostEqual(direction.error_ratio,.36)
        self.assertEqual(self.hub.authority(),(1,None))
        self.hub.range(dict(capture_id=3,roi_timestamp=10.1,sampled_at=10.1,
                            session_id=1,binding=3,source_bbox=EDGE,
                            distance_m=1.4,longitudinal_qualified=False))
        self.callback(event)
        self.assertIs(self.hub.visible_bearing(),direction)
        self.now = 10.95
        self.detector(4,10.93,EDGE)
        self.assertIsNone(self.hub.visible_bearing())

    def edge_transfer(self, issue=None):
        self.detector(1,10.,RIGHT)
        old = self.hub.visible_bearing()
        owner = (1,4,6)
        provisional = target(2,10.1)
        provisional["target"].update(zip(("session_id","binding","track_id"),owner))
        provisional["target"].update(bbox=EDGE,provisional=True,appearance_status="unknown",
                                     reason="track_handoff")
        provisional["candidates"][0].update(bbox=EDGE,track_id=owner[2])
        provisional["reacquire"] = dict(provisional=True,reason="trial_started")
        self.now = 10.12
        self.hub.image(2,10.1,1,self.image)
        self.callback(provisional)
        self.assertIsNone(self.hub.visible_bearing())
        current = target(3,10.2)
        current["target"].update(zip(("session_id","binding","track_id"),owner))
        current["target"].update(bbox=EDGE,review_origin_until=15.2,reason="track_continuity")
        current["candidates"][0].update(bbox=EDGE,track_id=owner[2],previous_seen_at=10.1,
                                         previous_bbox=EDGE)
        current["reacquire"] = dict(provisional=False,reason="supported_committed",
            committed_review=dict(track_id=owner[2],ambiguous_return=False,negative_count=0,
                                  mature=False,discontinuous_reacquisition=True,deadline=15.2),
            learning_review=dict(binding=owner[1],track_id=owner[2],positive_count=0,
                                 reason="reacquisition_learning_pending"))
        if issue == "uncommitted":
            current["reacquire"]["reason"] = "trial_pending"
        if issue == "competition":
            current["candidates"].append(dict(track_id=8,bbox=LEFT,ambiguous=False))
        if issue == "unsupported":
            current["target"]["appearance_status"] = "unknown"
        if issue == "different_predecessor":
            current["candidates"][0]["previous_seen_at"] = 10.05
        if issue == "ir":
            self.now = 10.16
            self.hub.infrared("side_ir",self.now)
        if issue == "epoch":
            self.now = 10.26
            self.assertTrue(self.hub.bind_camera(2,binding(),lambda:2,gesture_after=10.25))
        self.now = 10.28
        self.hub.image(3,10.2,2 if issue == "epoch" else 1,self.image)
        self.callback(current)
        return old,provisional,current

    def test_exclusive_committed_edge_can_transfer_bearing_without_any_metric_or_search(self):
        first,provisional,confirmed = self.edge_transfer()
        accepted = self.hub.visible_bearing()
        self.assertEqual((accepted.cap,accepted.identity),(3,(1,4,6)))
        self.assertAlmostEqual(accepted.error_ratio,.36)
        self.assertEqual(self.hub.authority(),(1,None))
        self.assertIsNone(self.hub.loss_search(None))
        self.assertEqual(self.hub.bearing_interlock(None,first),"owner_or_camera_changed")
        self.callback(provisional)
        self.assertIs(self.hub.visible_bearing(),accepted)
        self.now = 10.32
        self.hub.infrared("side_ir",self.now)
        self.assertEqual(self.hub.bearing_interlock(None,accepted),"side_ir")
        self.now = 10.34
        self.callback(confirmed)
        self.assertEqual(self.hub.bearing_interlock(None,accepted),"alignment_bearing_revoked_by_ir")

    def test_incomplete_edge_transfer_never_grants_bearing(self):
        for issue in ("uncommitted", "competition", "unsupported", "different_predecessor", "ir", "epoch"):
            with self.subTest(issue=issue):
                self.setUp()
                self.edge_transfer(issue)
                self.assertIsNone(self.hub.visible_bearing())

    def test_transferred_edge_owner_can_update_but_cannot_replay_after_true_loss(self):
        _old,_provisional,confirmed = self.edge_transfer()
        first = self.hub.visible_bearing()
        self.now = 10.34
        current = {**confirmed,
                   "target":{**confirmed["target"],"capture_id":4,"captured_at":10.3,"last_seen_at":10.3},
                   "candidates":[{**confirmed["candidates"][0], "previous_seen_at":10.2}]}
        self.hub.image(4,10.3,1,self.image)
        self.callback(current)
        latest = self.hub.visible_bearing()
        self.assertEqual((latest.cap,latest.identity),(4,first.identity))
        self.assertEqual(self.hub.bearing_interlock(None,first),"alignment_bearing_superseded")
        self.now = 10.43
        self.hub.image(5,10.4,1,self.image)
        lost = {**current["target"],"capture_id":5,"captured_at":10.4,
                "bbox":None,"detected":False,"status":"searching","reason":"no_real_detection"}
        self.callback(dict(target=lost,candidates=[]))
        self.callback(current)
        self.assertIsNone(self.hub.visible_bearing())

    def test_ir_pause_and_camera_rebinding_revalidate_using_original_capture(self):
        self.detector(1,10.,RIGHT)
        first = self.hub.visible_bearing()
        self.now = 10.05
        self.hub.infrared("side_ir",self.now)
        self.assertEqual(self.hub.bearing_interlock(None,first),"side_ir")
        self.now = 10.09
        self.hub.infrared(None,self.now)
        self.assertEqual(self.hub.bearing_interlock(None,first),"alignment_bearing_revoked_by_ir")
        self.detector(2,10.07,RIGHT)
        second = self.hub.visible_bearing()
        self.hub.operator("gesture_paused")
        self.assertEqual(self.hub.bearing_interlock(None,second),"gesture_paused")
        self.hub.operator(None)
        self.assertEqual(self.hub.bearing_interlock(None,second),"alignment_bearing_unavailable")
        self.now = 10.15
        self.detector(3,10.12,RIGHT)
        latest = self.hub.visible_bearing()
        self.now = 10.20
        self.assertTrue(self.hub.bind_camera(2,binding(),lambda: 2,gesture_after=10.17))
        self.assertEqual(self.hub.bearing_interlock(None,latest),"camera_rebound_requires_new_gesture")
        self.detector(4,10.18,RIGHT,gen=2)
        self.hub.confirm_rebound_gesture(dict(capture_id=4,captured_at=10.18,owner=list(OWNER),
                                             reason="start_gesture_confirmed",accepted=True))
        self.hub.operator(None)
        self.assertEqual(self.hub.bearing_interlock(None,latest),"owner_or_camera_changed")
        self.now = 10.24
        self.detector(5,10.22,LEFT,gen=2)
        self.assertEqual(self.hub.visible_bearing().camera_generation,2)


class ArchivedVisibleBearingTest(unittest.TestCase):
    def test_recorded_left_and_right_from_original_pixels_and_detector_clocks(self):
        root = Path(__file__).resolve().parents[1]
        run_id = "run_20261123_213135_234b8eaf"
        run = next((root/folder/run_id for folder in ("recorded_runs", "runs")
                    if (root/folder/run_id/"events.jsonl").is_file()),None)
        if run is None:
            self.skipTest("21:31 archive unavailable")
        with (run/"events.jsonl").open() as stream:
            rows = list(map(json.loads,stream))
        detections = {d["target"]["capture_id"]:d for d in rows if d["event"] == "target"}
        captures = {d["capture_id"]:d for d in rows if d["event"] == "capture"}
        ranges = {d["range"]["capture_id"]:d for d in rows if d["event"] == "range"}
        started = next(d for d in rows if d["event"] == "attue_start")
        confirmed = next(d for d in rows if d["event"] == "gesture_identity_confirmation" and d["accepted"])
        with (run/"scenes/index.jsonl").open() as stream:
            scenes = {d["cap"]:d for d in map(json.loads,stream)}
        with (run/"vio_recording/gray_index.csv").open(newline="") as stream:
            gray = {int(d["capture_frame_id"]):d for d in csv.DictReader(stream)}
        raster = np.memmap(run/"vio_recording/gray8.bin",mode="r",dtype=np.uint8)
        now = [confirmed["emitted_at"]]
        hub = LiveSensorHub(started["config"]["mount"],lambda: now[0])
        hub.operator(None)
        for cap, expected in ((447,.26294), (454,.30463), (805,-.18985), (1310,.28668),
                              (1373,-.28325), (1555,None), (1558,-.39761)):
            with self.subTest(cap=cap):
                source = detections[cap]
                capture = captures[cap]
                stamp = capture["captured_at"]
                color_stamp = capture["camera_timing"]["color_capture_monotonic"]
                self.assertEqual(stamp,source["target"]["captured_at"])
                if cap in scenes:
                    tile = scenes[cap]
                    self.assertEqual(tile["color_exposure_s"],color_stamp)
                    frame = cv2.imread(str(run/"scenes"/(tile["key"]+"-gray.png")),cv2.IMREAD_GRAYSCALE)
                    generation = tile["camera_generation"]
                else:
                    tile = gray[cap]
                    self.assertEqual(float(tile["pair_monotonic_s"]),stamp)
                    offset, length = int(tile["offset"]),int(tile["bytes"])
                    frame = raster[offset:offset+length].reshape(int(tile["height"]),int(tile["width"]))
                    generation = int(tile["camera_generation"])
                self.assertIsNotNone(frame)
                now[0] = capture["emitted_at"]
                hub.image(cap,stamp,generation,frame,color_exposure_s=color_stamp)
                now[0] = source["emitted_at"]
                hub.infrared(None,now[0])
                hub.target(source["target"],source["candidates"],source.get("correction"),source.get("reacquire"))
                visible, reason = hub.visible_bearing_status()
                if expected is None:
                    self.assertIsNone(visible)
                    self.assertEqual(reason,"alignment_bearing_unavailable")
                    now[0] = ranges[cap]["emitted_at"]
                    hub.range(ranges[cap]["range"])
                    self.assertIsNone(hub.visible_bearing())
                    continue
                self.assertIsNone(reason)
                self.assertEqual((visible.cap,visible.exposure_s,visible.received_s),(cap,color_stamp,now[0]))
                self.assertAlmostEqual(visible.error_ratio,expected,places=4)
                self.assertTrue(all(p.xy is None for p in hub.take_people()))
                if cap == 1558:
                    self.assertEqual(visible.identity,(1,3,3))
                    self.assertEqual(hub.authority(),(1,None))
                    now[0] = ranges[cap]["emitted_at"]
                    hub.infrared(None,now[0])
                    hub.range(ranges[cap]["range"])
                    self.assertIs(hub.visible_bearing(),visible)
                    self.assertEqual(hub.authority(),(1,None))


if __name__ == "__main__":
    unittest.main()
