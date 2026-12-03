import threading
import time
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from attue import live_mapping as lm


H,W=480,640
MOUNT=dict(camera_x_m=.58,camera_y_m=0.,camera_height_m=.70,pitch_down_deg=0.,roll_indicator_deg=0.)
K=np.array([[440.,0.,320.],[0.,440.,240.],[0.,0.,1.]])
INTR=dict(width=W,height=H,fx=440.,fy=440.,cx=320.,cy=240.)
DIST=dict.fromkeys(("k1","k2","p1","p2","k3","k4","k5","k6"),0.)
DIST["model"]="OBCameraDistortionModel.BROWN_CONRADY_K6"
BINDING=dict(model="gemini335",device={"serial":"synthetic"},
             pixel_domain="gemini335_registered_rgb",registration="sdk_depth_to_color",alignment="software",
             orientation=dict(coordinate_space="gemini335_registered_rgb",rotation_deg=0,
                              color_mirrored=False,depth_mirrored=False),
             intrinsics=INTR,rgb_profile=dict(width=W,height=H),
             depth_profile=dict(width=W,height=H,depth_unit="mm"),distortion=DIST)


def frame(cap, image, depth, *, boxes=(), gen=1):
    return lm.MappingInput(cap,gen,1000000+cap*100000,1000100+cap*100000,1+cap*.1,1.0001+cap*.1,
                           image,depth,BINDING,boxes)


class LiveMappingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.texture=cv2.GaussianBlur(np.random.default_rng(23).integers(0,256,(H,W),dtype=np.uint8),(3,3),.7)
        cls.depth=np.full((H,W),2000,np.uint16)

    def test_metric_axle_pose_vs_known_optical_turn_and_gyro(self):
        a=-.038
        rotation=cv2.Rodrigues(np.array([0.,a,0.]))[0]
        turned=cv2.warpPerspective(self.texture,K@rotation.T@np.linalg.inv(K),(W,H))
        mapper=lm.LocalMapper(MOUNT,gyro_to_color=np.eye(3))
        first=mapper.process(frame(1,self.texture,self.depth))
        self.assertIsNone(first.pose)
        samples=[(t,0.,a/.1,0.) for t in range(1100000,1200001,10000)]
        second=mapper.process(replace(frame(2,turned,self.depth),gyro_samples=samples))
        self.assertEqual(second.quality,"tracking",second.reason)
        self.assertAlmostEqual(second.color_pose[2],-a,delta=.003)
        self.assertAlmostEqual(second.color_pose[1],MOUNT["camera_x_m"]*np.sin(a),delta=.008)
        self.assertLess(second.imu_residual_deg,.3)
        self.assertGreater(second.inliers,25)
        self.assertNotEqual(second.pose,second.color_pose)
        self.assertFalse(second.grid.flags.writeable)

    def test_black_dropout_and_new_generation_never_keep_old_pose(self):
        mapper=lm.LocalMapper(MOUNT)
        mapper.process(frame(1,self.texture,self.depth))
        good=mapper.process(frame(2,self.texture,self.depth))
        blank=np.zeros_like(self.texture)
        lost=mapper.process(frame(3,blank,self.depth))
        self.assertIsNone(lost.pose)
        self.assertGreater(lost.epoch,good.epoch)
        unknown=mapper.process(frame(4,self.texture,self.depth,boxes=None))
        self.assertIsNone(unknown.pose)
        self.assertTrue((unknown.grid==1).any())
        self.assertFalse((unknown.static==1).any())
        fresh=mapper.process(frame(1,self.texture,self.depth,gen=2))
        self.assertIsNone(fresh.pose)
        self.assertGreater(fresh.epoch,lost.epoch)
        with self.assertRaises(ValueError):
            mapper.process(frame(5,self.texture,self.depth,gen=1))

    def test_person_black_torso_missing_does_not_create_persistent_wall(self):
        depth=np.zeros_like(self.depth)
        # A small foreground return near the feet; torso has no depth.
        depth[300:340,290:345]=1400
        geom=lm.pc.camera_geometry(BINDING,depth.shape)
        grid,static,dynamic,background=lm._current_layers(depth,geom,MOUNT,((.4,.2,.6,.85),))
        self.assertTrue((grid==1).any())
        self.assertEqual(len(background),0)
        self.assertFalse(dynamic.any())
        depth[140:320,290:345]=1400
        grid,static,dynamic,background=lm._current_layers(depth,geom,MOUNT,((.4,.2,.6,.85),))
        self.assertTrue(dynamic.any())
        self.assertTrue((grid[dynamic]==1).all())
        self.assertEqual(len(background),0)

    def test_single_projection_matches_reference_for_holes_boundaries_and_mixed_people(self):
        from attue.evidence_map import indices,person_candidates
        mount=dict(MOUNT,pitch_down_deg=16.1,roll_indicator_deg=-1.24)
        geom=lm.pc.camera_geometry(BINDING,self.depth.shape)
        rng=np.random.default_rng(27)
        raw=rng.choice([0,149,150,1250,1600,4000,14000,20000,20001],size=self.depth.shape).astype(np.uint16)
        raw[97:290,185:335]=1130
        allowed=((.29,.2,.53,.64),(.76,.1,.96,.9))
        for boxes in (None,(),allowed):
            with self.subTest(boxes=boxes):
                grid,static,dynamic,observed=lm._current_layers(raw,geom,mount,boxes)
                reference=lm.pc.make_grid(raw,geom,mount,boxes or ())
                expected=reference.copy()
                foreground=np.zeros(reference.shape,bool)
                world=np.empty((0,3))
                if boxes is None:
                    expected[expected==1]=-1
                else:
                    stride,u,v,rays=lm.pc._sample_rays(geom)
                    z=raw[::stride,::stride]*.001
                    valid=(z>=lm.pc._MIN_DEPTH_MM*.001)&(z<=lm.pc._MAX_DEPTH_MM*.001)
                    points=lm.pc.to_base(rays*z[...,None],mount)
                    people=person_candidates(raw,geom,boxes,u,v,z)
                    hits=valid&(points[...,2]>.035)&(points[...,2]<=lm.pc._BODY_TOP_M)
                    rr,cc=indices(points[people&valid],np.array(lm.ORIGIN),lm.pc.RESOLUTION,grid.shape)
                    foreground[rr,cc]=reference[rr,cc]==1
                    expected[foreground]=-1
                    rr,cc=indices(points[hits&~people],np.array(lm.ORIGIN),lm.pc.RESOLUTION,grid.shape)
                    expected[rr,cc]=1
                    bg=hits&(z<3.5)&~people
                    for x,y,r,b in boxes:
                        bg &= ~((u>=x*geom.width)&(u<=r*geom.width)&(v>=y*geom.height)&(v<=b*geom.height))
                    world=points[bg]
                np.testing.assert_array_equal(grid,reference)
                np.testing.assert_array_equal(static,expected)
                np.testing.assert_array_equal(dynamic,foreground)
                np.testing.assert_array_equal(observed,world)

    def test_box_windows_cover_distorted_rows_and_columns_including_edge_pixels(self):
        # Distorted RGB projected coordinates need not be monotone in a row.
        # Include edge-touching boxes, overlap, empty boxes and a remote corner.
        geom=lm.pc.camera_geometry(BINDING,self.depth.shape)
        vv,uu=np.mgrid[0:geom.height:7,0:geom.width:7]
        u=uu+37*np.sin(vv/19.)
        v=vv+31*np.sin(uu/29.)
        bounds=(u.min(axis=0),u.max(axis=0),v.min(axis=1),v.max(axis=1))
        boxes=((0.,0.,.18,.30),(.09,.03,.46,.4),(.90,.86,1.,1.),(.50,.50,.51,.51))
        for box in boxes:
            l,t,r,b=np.asarray(box)*[geom.width,geom.height,geom.width,geom.height]
            actual=(u>=l)&(u<=r)&(v>=t)&(v<=b)
            via_window=np.zeros_like(actual)
            for _,_,window in lm._box_windows((box,),geom,bounds):
                via_window[window]=actual[window]
            np.testing.assert_array_equal(actual,via_window)

    def test_prepared_current_evidence_is_shared_but_history_writes_are_private(self):
        raw=frame(1,self.texture,self.depth)
        layers=lm.prepare_current(raw,MOUNT)
        self.assertTrue(all(not a.flags.writeable for a in layers))
        original=layers[1].copy()
        mapper=lm.LocalMapper(MOUNT)
        with patch.object(lm,"_current_layers",side_effect=AssertionError("unexpected extra projection")):
            out=mapper.process(replace(raw,prepared_layers=layers))
        self.assertIs(out.grid,layers[0])
        self.assertIs(out.dynamic,layers[2])
        self.assertFalse(np.shares_memory(out.static,layers[1]))
        np.testing.assert_array_equal(out.static,original)
        self.assertFalse(out.static.flags.writeable)
        with self.assertRaises(ValueError):
            mapper.process(replace(frame(2,self.texture,self.depth),prepared_layers=(layers[0],layers[1],layers[2][0],layers[3])))

    def test_source_floor_recovery_and_intervening_contact(self):
        h=lm._StaticHistory()
        origin=(0.,0.,0.)
        grid=np.full(lm.pc.GRID_SHAPE,-1,np.int8)
        geom=lm.pc.camera_geometry(BINDING,self.depth.shape)
        region=(slice(77,84),slice(23,30))
        grid[region]=0
        def update(cap,data):
            static=data.copy()
            recovered,_=h.merge(frame(cap,self.texture,self.depth),origin,1,data,static,np.zeros(data.shape,bool),
                                np.empty((0,3)),geom,MOUNT)
            return recovered,static
        update(1,grid)
        hole=grid.copy();hole[region]=-1
        rec,static=update(2,hole)
        self.assertEqual(rec,49)
        self.assertTrue((static[region]==0).all())
        hit=hole.copy();hit[80,26]=1
        update(3,hit)
        rec,static=update(4,hole)
        self.assertEqual(static[80,26],-1)
        self.assertEqual(rec,48)

    def test_skew_and_latest_generation_with_inflight_work(self):
        mapper=lm.LocalMapper(MOUNT)
        p=frame(1,self.texture,self.depth)
        with self.assertRaises(ValueError):
            mapper.process(replace(p,depth_device_us=p.color_device_us+10000))
        called=threading.Event()
        release=threading.Event()
        worker=lm.MappingWorker(MOUNT)
        original=worker.mapper.process
        def delayed(packet):
            if packet.camera_generation==1:
                called.set()
                release.wait(2)
            return original(packet)
        with patch.object(worker.mapper,"process",side_effect=delayed):
            worker.start()
            try:
                self.assertTrue(worker.submit(p))
                self.assertTrue(called.wait(2))
                worker.submit(frame(2,self.texture,self.depth))
                worker.submit(frame(1,self.texture,self.depth,gen=2))
                self.assertGreater(worker.dropped,0)
                self.assertFalse(worker.submit(p))
                release.set()
                end=time.monotonic()+3
                while worker.latest() is None and time.monotonic()<end:
                    time.sleep(.01)
                self.assertEqual(worker.latest().camera_generation,2)
                self.assertIsNone(worker.latest().pose)
                self.assertLessEqual(worker.latest().mapping_submitted_at, worker.latest().mapping_started_at)
                self.assertLessEqual(worker.latest().mapping_started_at, worker.latest().published_at)
                self.assertIsNone(worker.error)
            finally:
                release.set()
                worker.close()

    def test_navigation_keeps_receiving_after_a_rejected_pair(self):
        from attue.live_sensor import SensorBatch
        from attue.live_session import Navigation
        p=frame(1,self.texture,self.depth)
        good=frame(2,self.texture,self.depth)
        batches=iter([SensorBatch((replace(p,depth_exposure_s=p.color_exposure_s+.04),),(),(),()),
                      SensorBatch((good,),(),(),())])
        events=[]
        hub=SimpleNamespace(poll=lambda:next(batches),authority=lambda:(1,None))
        log=SimpleNamespace(emit=lambda name,**fields:events.append((name,fields)))
        worker=lm.MappingWorker(MOUNT).start()
        nav=Navigation(hub,MOUNT,log,".",mapper=worker,graph=False)
        try:
            nav.step()
            self.assertNotIn((1,1),nav.frames)
            rejects=[fields for event,fields in events if event=="attue_exposure_clock"]
            self.assertEqual([fields["decision"] for fields in rejects],["discarded_at_mapping"])
            nav.step()
            self.assertIn((1,2),nav.frames)
            end=time.monotonic()+3
            while worker.latest() is None and time.monotonic()<end:
                time.sleep(.01)
            self.assertEqual(worker.latest().cap,2)
            self.assertIsNone(worker.error)
        finally:
            nav.close()


if __name__=="__main__":
    unittest.main()

