"""Recover an in-place visual search using the production route and writer gates."""
from dataclasses import replace
from pathlib import Path
import csv
import json
import unittest

import cv2
import numpy as np

from attue.live_planner import LivePlanner
from attue.live_sensor import LiveSensorHub, LossSearch
import test_fast_control_handoff2124 as handoff
from test_live_pipeline import LEGACY


@unittest.skipUnless((LEGACY / "continuous_follow/navigation_runtime.py").is_file(),
                     "requires the installed pure wheel model")
class RecoveredWheelSearchTest(unittest.TestCase):
    def fixture(self):
        f = handoff.FastControlHandoffTest()
        f.setUp()
        self.addCleanup(f.doCleanups)
        return f

    def frame(self, f, stamp, x, *, box=(.53, .1, .82, .90), detected=True,
              fresh_wheel=True, epoch=1, infrared=None, yaw=0.):
        f.clock.now = stamp
        if fresh_wheel:
            f.ctl.feedback()
        f.offer(box=box, target_detected=detected, publish_range=False, wait=False,
                infrared=infrared)
        us = round(stamp*1e6)
        pose = (x, 0., yaw)
        f.mapper.result = replace(f.mapper.result, cap=f.cap, epoch=epoch,
            color_device_us=us, depth_device_us=us, published_at=stamp, color_exposure_s=stamp,
            depth_exposure_s=stamp, pose=pose, color_pose=pose)
        f.nav.step()

    def disagreement(self):
        f = self.fixture()
        self.frame(f, 10.05, 0.)
        self.frame(f, 10.10, .12)
        self.assertFalse(f.nav.wheel_agrees)
        self.assertEqual(f.nav.execution_read(f.clock()), (None, "wheel_vision_disagreement"))
        f.ctl.tick()
        self.assertEqual(f.motor.confirmed_pair, (0,0))
        return f

    def test_post_fault_map_and_real_edge_heartbeat_only_authorize_rotation(self):
        f = self.disagreement()
        self.frame(f, 10.16, .12, box=(.75, .1, 1., .9))
        self.assertTrue(f.nav.wheel_agrees)
        route, hazard = f.nav.execution_read(f.clock())
        self.assertIsNone(hazard)
        p = route.plan
        self.assertEqual((p.action,p.distance_m,p.search_anchor), ("search_right",0.,(3,10.10)))
        self.assertEqual(p.target_stamp,10.10)
        self.assertEqual(p.authority_stamp,10.16)

    def test_old_bearing_after_fault_is_bounded_by_original_epoch_and_time(self):
        f = self.fixture()
        self.frame(f, 10.05, 0.)
        self.frame(f, 10.10, .12, box=(.75,.1,1.,.9))
        self.assertFalse(f.nav.wheel_agrees)
        f.ctl.tick()
        self.frame(f, 10.16, .12, box=(.80,.1,1.,.9))
        self.assertTrue(f.nav.wheel_agrees)
        route, hazard = f.nav.execution_read(f.clock())
        self.assertIsNone(hazard)
        p = route.plan
        self.assertEqual((p.action,p.distance_m,p.search_anchor), ("search_right",0.,(2,10.05)))
        self.assertEqual((p.search_recovery_at,p.authority_stamp,p.search_deadline_s),(10.10,10.16,13.05))
        self.assertTrue(p.wheel_search_recovery)
        self.assertLess(p.target_stamp,p.search_recovery_at)
        self.assertIsNone(f.hub.exploration_support(f.clock()))
        f.ctl.tick()
        left,right=f.motor.confirmed_pair
        self.assertGreater(left,0)
        self.assertEqual(left,-right)

        self.frame(f, 10.21, .12, detected=False)
        self.assertTrue(f.nav.execution_read(f.clock())[0].plan.wheel_search_recovery)
        self.assertEqual(f.nav.route.plan.search_anchor,p.search_anchor)
        self.assertEqual(f.nav.route.plan.search_deadline_s,p.search_deadline_s)
        self.assertIsNone(f.hub.exploration_support(f.clock()))

    def test_ir_and_pause_during_the_fault_do_not_reopen_an_old_direction(self):
        for event in ("front_ir","gesture_paused"):
            with self.subTest(event=event):
                f = self.fixture()
                self.frame(f, 10.04, 0.)
                self.frame(f, 10.10, .12, box=(.75,.1,1.,.9))
                f.ctl.tick()
                f.clock.now = 10.12
                if event == "front_ir":
                    f.hub.infrared(event, f.clock())
                else:
                    f.hub.operator(event)
                    f.hub.operator(None)
                self.frame(f, 10.16, .12, box=(.81,.1,1.,.9))
                f.ctl.tick()
                self.assertEqual(f.motor.confirmed_pair,(0,0))

    def test_repeated_negative_images_do_not_renew_the_actual_turn(self):
        f = self.fixture()
        self.frame(f, 10.05, 0.)
        self.frame(f, 10.10, .12, box=(.75,.1,1.,.9))
        f.ctl.tick()
        self.frame(f, 10.16, .12, box=(.80,.1,1.,.9))
        f.ctl.tick()
        yaw = 0.
        for step in range(1,62):
            stamp = round(10.16+step*.05,2)
            pair = f.motor.confirmed_pair
            _, angular = f.model.motion(*pair)
            yaw += .05*angular  # ideal actuator model, not field feedback
            f.motor.feedback_pair = pair
            self.frame(f, stamp, .12, detected=False, yaw=yaw)
            f.ctl.tick()
            left,right = f.motor.confirmed_pair
            self.assertEqual(left,-right)
            self.assertLessEqual(abs(left),5)
            if stamp >= 13.05:
                self.assertEqual((left,right),(0,0))
        self.assertLess(np.rad2deg(yaw),-10.)

    def test_stale_map_invalid_wheels_or_missing_original_image_withholds_recovery(self):
        f = self.fixture()
        self.frame(f, 10.05, 0.)
        self.frame(f, 10.10, .12, box=(.75,.1,1.,.9))
        f.ctl.tick()
        self.frame(f, 10.16, .12, box=(.80,.1,1.,.9))
        search = f.hub.loss_search(f.clock())
        view = f.nav.observation
        self.assertEqual(f.nav._wheel_search_recovery_at(search,view,f.clock()),10.10)
        self.assertIsNone(f.nav._wheel_search_recovery_at(replace(search,observed=False),view,f.clock()))
        self.assertIsNone(f.nav._wheel_search_recovery_at(search,replace(view,epoch=2),f.clock()))
        self.assertIsNone(f.nav._wheel_search_recovery_at(search,replace(view,depth_exposure_s=10.14),f.clock()))
        f.nav.control_wheels[-1]=(10.16,0.,0.,False)
        self.assertIsNone(f.nav._wheel_search_recovery_at(search,view,f.clock()))


class RecordedLossFragmentTest(unittest.TestCase):
    def test_real_673_682_686_bearing_and_archived_map_age(self):
        root = Path(__file__).resolve().parents[1]
        run = next((root / p / "run_20261123_200515_c4be03d6" for p in ("recorded_runs", "runs")
                    if (root / p / "run_20261123_200515_c4be03d6/events.jsonl").exists()), None)
        if run is None:
            self.skipTest("20:05 original field archive is unavailable")
        by_kind = {}
        for line in (run/"events.jsonl").read_text().splitlines():
            row = json.loads(line)
            by_kind.setdefault(row["event"],[]).append(row)
        start = by_kind["attue_start"][0]
        target = {d["target"]["capture_id"]:d for d in by_kind["target"]}
        captures = {d["capture_id"]:d for d in by_kind["capture"]}
        scenes = {d["cap"]:d for ln in (run/"scenes/index.jsonl").read_text().splitlines()
                  if (d:=json.loads(ln))}
        with (run/"vio_recording/gray_index.csv").open(newline="") as stream:
            gray = {int(d["capture_frame_id"]):d for d in csv.DictReader(stream)}
        raster = np.memmap(run/"vio_recording/gray8.bin", mode="r",dtype=np.uint8)
        clock = [start["emitted_at"]]
        hub = LiveSensorHub(start["config"]["mount"], lambda:clock[0])
        hub.operator(None)
        for cap in (673,682,686):
            callback = target[cap]
            stamp = captures[cap]["captured_at"]
            self.assertEqual(callback["target"]["captured_at"],stamp)
            if cap in scenes:
                row = scenes[cap]
                self.assertEqual(row["color_exposure_s"],captures[cap]["camera_timing"]["color_capture_monotonic"])
                image = cv2.imread(str(run/"scenes"/(row["key"]+"-gray.png")),cv2.IMREAD_GRAYSCALE)
                gen = row["camera_generation"]
            else:
                row = gray[cap]
                self.assertEqual(float(row["pair_monotonic_s"]),stamp)
                lo,length = int(row["offset"]),int(row["bytes"])
                image = raster[lo:lo+length].reshape(int(row["height"]),int(row["width"]))
                gen = int(row["camera_generation"])
            clock[0]=captures[cap]["emitted_at"]
            hub.image(cap,stamp,gen,image)
            clock[0]=callback["emitted_at"]
            hub.infrared(None,clock[0])
            hub.target(callback["target"],callback["candidates"],callback["correction"],callback["reacquire"])
        support = hub.loss_search(clock[0])
        self.assertTrue(support.observed)
        self.assertEqual((support.anchor_cap,support.loss_cap,support.direction),(673,686,-1))
        fault = next(d for d in by_kind["attue_wheel_state"] if d.get("cap")==674 and d["phase"]=="fault")
        healed = next(d for d in by_kind["attue_wheel_state"] if d.get("cap")==687 and d["phase"]=="evidence_recovered")
        self.assertLess(support.anchor_s,fault["event_at"])
        self.assertGreater(support.loss_s,fault["event_at"])
        self.assertAlmostEqual(healed["emitted_at"]-start["emitted_at"],23.336,places=3)
        self.assertTrue(all(c not in scenes and c not in gray for c in (687,692,696)))
        for cap in (686,701,707):
            self.assertIn(cap,scenes)
            published=next(d for d in by_kind["attue_control_view"] if d["cap"]==cap
                           and d["emitted_at"]>=healed["emitted_at"])
            self.assertGreater(published["emitted_at"]-published["exposure"],.25)
        fresh=next(d for d in by_kind["attue_control_view"] if d["cap"]==714)
        self.assertLess(fresh["emitted_at"]-fresh["exposure"],.25)
        self.assertEqual(target[712]["target"]["last_seen_at"],target[696]["target"]["captured_at"])

        # This is a geometry comparison only. The last positive CAP696
        # has no archive image, so these negative callbacks are not live
        # authority stitched onto the shortened CAP686 replay above.
        for cap, heartbeat, expected in ((707,704,"hold"),(714,712,"search_right"),(721,718,"search_right")):
            with self.subTest(map_cap=cap):
                view=next(d for d in by_kind["attue_control_view"] if d["cap"]==cap)
                row=scenes[cap]
                self.assertEqual(row["depth_exposure_s"],view["exposure"])
                authority=target[heartbeat]
                self.assertEqual(authority["target"]["last_seen_at"],target[696]["target"]["captured_at"])
                self.assertLessEqual(authority["emitted_at"],view["emitted_at"])
                loss=LossSearch(1,support.identity,support.anchor_cap,support.anchor_s,support.direction,
                                heartbeat,authority["target"]["captured_at"],authority["emitted_at"],
                                edge_only=True,bearing_s=target[696]["target"]["captured_at"])
                self.assertFalse(loss.observed)
                with np.load(run/"scenes"/(row["key"]+"-cells.npz"),allow_pickle=False) as grids:
                    p=LivePlanner().plan(grids["static"],grids["dynamic"],origin=tuple(row["origin"]),
                        resolution=row["resolution"],pose_odom=tuple(view["pose"]),cap=cap,
                        epoch=tuple(view["epoch"]),map_stamp=view["exposure"],target_odom=None,
                        target_id=loss.identity,target_stamp=loss.anchor_s,now=view["emitted_at"],
                        current_grid=grids["current"],search=loss,turn_remaining=loss.max_turn)
                self.assertEqual((p.action,p.distance_m),(expected,0.))
                if expected == "hold":
                    self.assertEqual(p.reason,"stale_or_future_observation")
                else:
                    self.assertAlmostEqual(np.rad2deg(p.angle_rad),-21.)
                    writer=next(d for d in by_kind["attue_tick"] if d["t"]>=view["emitted_at"])
                    self.assertGreater(p.valid_until-view["emitted_at"],0.)
                    if cap == 714:
                        self.assertGreater(writer["t"],p.valid_until)
                    else:
                        self.assertLess(writer["t"],p.valid_until)

        # The actual provisional new binding cannot take control merely
        # because its box returns at the old appearance edge.
        for cap in (1097,1105):
            callback=target[cap]
            stamp=callback["target"]["captured_at"]
            image=(cv2.imread(str(run/"scenes"/(scenes[cap]["key"]+"-gray.png")),cv2.IMREAD_GRAYSCALE)
                   if cap in scenes else None)
            self.assertTrue(callback["target"]["provisional"])
            self.assertEqual(callback["target"]["binding"],2)
            clock[0]=captures[cap]["emitted_at"]
            hub.image(cap,stamp,1,image)
            clock[0]=callback["emitted_at"]
            hub.infrared(None,clock[0])
            hub.target(callback["target"],callback["candidates"],callback["correction"],callback["reacquire"])
            self.assertIsNone(hub.authority()[1])
            self.assertIsNone(hub.loss_search(None))


if __name__ == "__main__":
    unittest.main()
