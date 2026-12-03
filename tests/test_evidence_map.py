import unittest
from collections import deque
from pathlib import Path
from unittest.mock import patch

import numpy as np

from attue import perception as pc
from attue.evidence_map import EvidenceMap, cleared_by_depth
from attue.navigation_shadow import MapFrame, compose


class EvidenceMapTests(unittest.TestCase):
    def setUp(self):
        self.geom=pc.CameraGeometry(40,40,20.,20.,20.,20.,(0.,0.,0.,0.,0.))
        self.mount=dict(camera_x_m=0.,camera_y_m=0.,camera_height_m=.5,pitch_down_deg=0.,roll_indicator_deg=0.)
        self.worker=EvidenceMap.__new__(EvidenceMap)
        self.worker.run=self.worker.folder=Path(".")
        self.worker.mounts={(1,"test"):self.mount}
        self.worker.records={}; self.worker.pairs={}; self.worker.capture_times={}
        self.worker.detections=[];self.worker.pub=[];self.worker.history=deque()
        self.worker.epoch=None;self.worker.map=None;self.worker.ttl=1.;self.worker.last_evidence={}
        self.depth={}
        load=patch.object(pc,"_read_depth",side_effect=lambda folder,record:self.depth[record["cap"]])
        geom=patch.object(pc,"camera_geometry",return_value=self.geom)
        load.start();geom.start();self.addCleanup(load.stop);self.addCleanup(geom.stop)

    def frame(self,cap,time,pixels,pose=(0.,0.,0.),epoch=1):
        depth=np.zeros((40,40),np.uint16)
        for y,x,mm in pixels:depth[y,x]=mm
        self.depth[cap]=depth
        stamp=int(round(time*1e6))
        frame=MapFrame(cap,1,epoch,time,pose,np.full(pc.GRID_SHAPE,-1,np.int8),(pc.X_MIN,pc.Y_MIN),
                       pc.RESOLUTION,time,stamp,stamp)
        self.worker.pairs[(1,time,stamp,stamp)]=time+.015
        self.worker.records[(1,time)]=({"cap":cap,"camera_binding":{"device":{"serial":"test"}}},[])
        self.worker.capture_times[(cap,time)]=1
        return frame

    def detection(self,cap,t,available,box=(.25,.25,.75,.75)):
        self.worker.detections.append((available,t,cap,[box]));self.worker.detections.sort()
        self.worker.pub=[r[0] for r in self.worker.detections]

    def test_only_eligible_camera_age_and_publication_can_label_current_hits(self):
        f=self.frame(100,10.,[])
        self.detection(99,9.8,9.95);self.worker.capture_times[(99,9.8)]=1
        self.detection(101,10.01,10.011);self.worker.capture_times[(101,10.01)]=1
        self.detection(100,10.,10.05)
        self.assertEqual(self.worker.boxes(f,10.015)[1],99)
        self.assertEqual(self.worker.boxes(f,10.06)[1],100)
        self.worker.capture_times[(99,9.8)]=2
        self.assertEqual(self.worker.boxes(f,10.015),([],None))

    def test_separate_contact_layers_preserve_person_and_background_at_publication(self):
        pixels=[(v,u,1000) for v in range(14,26) for u in range(16,25)]
        pixels.append((21,34,1200))  # separate solid surface outside the human box
        f=self.frame(100,10.,pixels)
        self.detection(100,10.,10.006)
        static,dyn=self.worker(f)
        merged,_=compose((static,dyn),f)
        expected=pc.make_grid(self.depth[100],self.geom,self.mount,[(.25,.25,.75,.75)])
        self.assertTrue(dyn.any())
        self.assertTrue(((static==1)&~dyn).any())
        self.assertTrue(np.all(merged[expected==1]==1))
        self.assertFalse((f.grid==1).any())  # expected live contacts came from the actual depth

    def test_late_same_exposure_box_does_not_extend_contact_band(self):
        f=self.frame(100,10.,[(20,20,1000)])
        self.detection(100,10.,10.06)
        with patch.object(pc,"make_grid",wraps=pc.make_grid) as make:
            self.worker(f)
        self.assertEqual(tuple(make.call_args.args[3]),())
        self.assertIsNone(self.worker.last_evidence["box_cap"])

    def test_two_view_static_confirmation_survives_occlusion_then_expires_or_resets(self):
        for next_epoch,t in ((1,2.5),(2,.1)):
            with self.subTest(epoch=next_epoch):
                self.worker.epoch=None
                f=self.frame(1,.2,[(20,20,1030)])
                self.worker(f)
                self.worker(self.frame(2,.5,[(20,20,980)],pose=(.05,0.,0.)))
                self.assertTrue(any(h.confirmed.any() for h in self.worker.history))
                self.worker(self.frame(3,.6,[(20,20,500)],pose=(.05,0.,0.)))
                self.assertGreater(self.worker.last_evidence["history_occupied_cells"],0)
                self.worker(self.frame(4,t,[],pose=(.05,0.,0.),epoch=next_epoch))
                self.assertEqual(self.worker.last_evidence["history_occupied_cells"],0)

    def test_ray_requires_center_to_see_through_a_thin_obstacle(self):
        point=np.array([[1.,0.,.5]])  # source optical centre; forward distance 1 m
        depth=np.full((40,40),1800,np.uint16)
        self.assertTrue(cleared_by_depth(point,(0.,0.,0.),self.geom,self.mount,depth)[0])
        for center in (0,500,1000):
            with self.subTest(center=center):
                depth[20,20]=center
                self.assertFalse(cleared_by_depth(point,(0.,0.,0.),self.geom,self.mount,depth)[0])


if __name__=="__main__":
    unittest.main()
