import unittest
from types import SimpleNamespace

import numpy as np

from attue.live_planner import MEASURED_BODY
from attue.start_area import StartArea


class StartAreaTest(unittest.TestCase):
    def observation(self, stamp=1., pose=(0.,0.,0.), epoch=1):
        grid=np.full((120,100),-1,np.int8)
        return SimpleNamespace(static=grid.copy(),grid=grid,dynamic=np.zeros(grid.shape,bool),
            camera_generation=1,epoch=epoch,pose=pose,depth_exposure_s=stamp,
            resolution=.05,origin=(-1.,-3.))

    def cell(self, x, y):
        return int((y+3.)/.05), int((x+1.)/.05)

    def test_fixed_space_does_not_advance_with_robot_or_clear_cells_beyond_edge(self):
        area=StartArea(1.25,MEASURED_BODY)
        obs=self.observation()
        self.assertEqual(area.apply(obs,arm=False)[1],0)
        initial,n=area.apply(obs,arm=True)
        self.assertGreater(n,0)
        self.assertEqual(obs.static[self.cell(1.43,.10)],-1)
        self.assertEqual(initial[self.cell(1.43,.10)],0)
        self.assertEqual(initial[self.cell(1.43,.58)],-1)
        moved,_=area.apply(self.observation(2.,(.90,0.,0.)),arm=False)
        self.assertEqual(moved[self.cell(1.33,.1)],0)
        self.assertEqual(moved[self.cell(1.65,.1)],-1)

    def test_contact_veto_survives_missing_depth_and_epoch_change(self):
        area=StartArea(1.25,MEASURED_BODY)
        obs=self.observation()
        area.apply(obs,arm=True)
        row,col=self.cell(1.63,.22)
        obs.grid[row,col]=1
        obs.dynamic[row,col]=True
        cells,_=area.apply(obs,arm=False)
        self.assertNotEqual(cells[row,col],0)
        reset,_=area.apply(self.observation(1.2),arm=False)
        self.assertEqual(reset[row,col],-1)
        self.assertEqual(area.apply(self.observation(1.3,epoch=2),arm=True)[1],0)
        self.assertEqual(area.apply(self.observation(1.5,epoch=2),arm=True)[1],0)

    def test_disabled_expired_and_abandoned(self):
        self.assertEqual(StartArea(0,MEASURED_BODY).apply(self.observation(),arm=True)[1],0)
        for obs in (self.observation(26.1), self.observation(6.,(0.,1.01,0.))):
            area=StartArea(1.25,MEASURED_BODY)
            area.apply(self.observation(),arm=True)
            self.assertEqual(area.apply(obs,arm=True)[1],0)

