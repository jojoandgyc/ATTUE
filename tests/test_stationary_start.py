"""Static-start evidence across independent local visual epochs."""
from dataclasses import replace
import unittest

import cv2
import numpy as np

from attue.live_planner import MEASURED_BODY
from attue.stationary_start import stationary_view
from test_live_mapping import H, W, K, MOUNT, frame


class StationaryStartTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(939)
        cls.background = cv2.GaussianBlur(rng.integers(0,256,(H,W),dtype=np.uint8),(3,3),.6)
        cls.depth = np.full((H,W),1700,np.uint16)
        cls.radius = MEASURED_BODY.radius

    def check(self,a,b):
        return stationary_view(a,b,MOUNT,self.radius)

    def test_masked_moving_foreground_and_static_background(self):
        changed = self.background.copy()
        person = changed[H//4:3*H//4,3*W//8:5*W//8]
        person[:] = np.roll(person,23,axis=0)
        boxes = ((.375,.25,.625,.75),)
        a = frame(1,self.background,self.depth,boxes=boxes)
        b = frame(4,changed,self.depth,boxes=boxes)
        self.assertTrue(self.check(a,b))
        self.assertFalse(self.check(a,replace(b,person_boxes=None)))
        self.assertFalse(self.check(a,replace(b,camera_generation=2)))
        self.assertFalse(self.check(b,a))
        self.assertFalse(self.check(a,replace(b,person_boxes=((0.,0.,1.,1.),))))

    def test_lateral_or_angular_displacement_exceeds_outer_corner_limit(self):
        a = frame(1,self.background,self.depth)
        moved = cv2.warpAffine(self.background,np.float32([[1,0,13],[0,1,0]]),(W,H))
        self.assertFalse(self.check(a,frame(2,moved,self.depth)))
        rotation = cv2.Rodrigues(np.array([0.,.039,0.]))[0]
        turned = cv2.warpPerspective(self.background,K@rotation.T@np.linalg.inv(K),(W,H))
        self.assertFalse(self.check(a,frame(2,turned,self.depth)))

    def test_changed_or_missing_depth_and_untextured_images_do_not_rearm(self):
        a = frame(1,self.background,self.depth)
        for d in (self.depth+150,np.zeros_like(self.depth)):
            self.assertFalse(self.check(a,frame(2,self.background,d)))
        plain = np.zeros_like(self.background)
        self.assertFalse(self.check(frame(1,plain,self.depth),frame(2,plain,self.depth)))


if __name__ == "__main__":
    unittest.main()
