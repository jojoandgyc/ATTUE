from dataclasses import replace
import math
import unittest
from types import SimpleNamespace

import numpy as np

from attue.navigation_shadow import (Layers, MapFrame, StoredRoute, Target, collision_grid,
                                     compose, in_body, in_world, recheck, search, select_warmup)
from attue.planner import Pose, Segment


class NavigationShadowTest(unittest.TestCase):
    def test_history_uses_only_prior_supported_exposures_in_same_epoch(self):
        caps=[(1,21.,1,0),(2,23.,1,1),(3,25.1,1,2),(4,26.,1,1),
              (5,27.,2,1),(6,31.,1,1),(7,30.1,1,1),(8,31.4,1,1),(9,31.9,1,1)]
        rows=[SimpleNamespace(cap=c,exposure_s=t,camera_generation=g,odom_epoch=e) for c,t,g,e in caps]
        warm,evaluated=select_warmup(rows,7,8,30.,5.)
        self.assertEqual([r.cap for r in warm],[4])
        self.assertEqual([r.cap for r in evaluated],[7,8])
        self.assertEqual(select_warmup(rows,7,8,30.,0.)[0],[])
        with self.assertRaises(ValueError): select_warmup(rows,10,15,35.,5.)

    def setUp(self):
        self.cells=np.zeros((120,150),np.int8)
        self.old=Pose(.4,.2,.16)
        self.arc=Segment(1.1,.85)
        points=tuple(self.arc.advance(self.old,i/20) for i in range(21))
        self.identity=("1","bind","person")
        self.target=Target(self.identity,10,2.1,2.15,1,(3.6,1.4))
        self.route=StoredRoute(2,1,9,2.0,self.identity,self.target.xy_world,points,True)
        new=points[5]
        self.frame=MapFrame(10,2,1,2.1,(new.x,new.y,new.yaw),self.cells,(-2.,-3.),.05,2.11,1,2)
        self.grid=collision_grid(self.cells,self.frame,(3.,1.))

    def test_actual_rotation_rejoins_old_arc_in_new_body_coordinates(self):
        result=recheck(self.route,self.frame,self.target,2.17,self.grid)
        self.assertTrue(result["clear"],result)
        self.assertAlmostEqual(result["car_yaw_change_deg"],math.degrees(.85/4))
        self.assertTrue(result["old_path_contains_bend"])
        self.assertGreater(result["checked_m"],0)
        self.assertGreater(result["checked_deg"],0)
        point=in_world(self.frame.pose,Pose(*result["transformed_end_xy_yaw"]))
        end=self.route.points_world[-1]
        self.assertAlmostEqual(point.x,end.x); self.assertAlmostEqual(point.y,end.y)

    def test_new_dynamic_obstacle_or_unknown_sweep_blocks_formerly_clear_arc(self):
        for code in (1,-1):
            occupied=self.cells.copy()
            occupied[:,62:72]=code  # x=1.10 to 1.60, in the front-corner sweep
            grid=collision_grid(occupied,self.frame,(3.,1.))
            result=recheck(self.route,self.frame,self.target,2.17,grid)
            self.assertFalse(result["clear"],result)
            self.assertEqual(result["reason"],"occupied" if code==1 else "unknown")

    def test_rejects_wrong_epoch_changed_identity_and_unpublished_or_old_evidence(self):
        cases=[(replace(self.route,epoch=2),self.target,2.17,"route_epoch_changed"),
               (self.route,replace(self.target,identity=("other",)),2.17,"identity_changed"),
               (self.route,replace(self.target,available=2.4),2.17,"target_expired_or_unpublished"),
               (self.route,replace(self.target,stamp=1.0),2.17,"target_expired_or_unpublished"),
               (self.route,self.target,2.5,"map_expired"),
               (replace(self.route,stamp=1.0),self.target,2.17,"route_expired"),
               (self.route,replace(self.target,xy_world=(5.,1.)),2.17,"target_moved")]
        for route,target,now,reason in cases:
            with self.subTest(reason=reason):
                self.assertEqual(recheck(route,self.frame,target,now,self.grid)["reason"],reason)

    def test_publishable_prefix_requires_real_planning_and_current_evidence(self):
        local=in_body(self.frame.pose,Pose(*self.target.xy_world,0))
        route,result=search(self.frame,self.cells,(local.x,local.y),self.target,2.2,300)
        self.assertEqual(result["strict"],"found")
        self.assertTrue(route.checked)
        blocked=np.full_like(self.cells,-1)
        route,result=search(self.frame,blocked,(local.x,local.y),self.target,2.2,300)
        self.assertEqual(result["candidate"],"found")
        self.assertFalse(route.checked)
        self.assertEqual(result["reason"],"unknown")

    def test_layer_interface_enforces_shapes_and_never_clears_unknown_on_departure(self):
        static=np.full_like(self.cells,-1)
        mask=np.zeros_like(static,bool); mask[3,2]=True
        active,n=compose(Layers(static,mask),self.frame)
        self.assertEqual((active[3,2],n),(1,1))
        mask[:]=False
        gone,n=compose((static,mask),self.frame)
        self.assertEqual((gone[3,2],n),(-1,0))
        with self.assertRaises(ValueError):
            compose((static,static),self.frame)


if __name__=="__main__":
    unittest.main()
