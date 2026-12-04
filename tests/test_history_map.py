import math
import unittest

import numpy as np

from attue.history_map import HistoryMap, _in_frame, _resample, _resample_center_free


class HistoryTests(unittest.TestCase):
    origin = (-2.,-2.)
    pose = (0.,0.,0.)

    def source(self):
        return np.full((4,4),-1,dtype=np.int8)

    def test_same_pose_raw_priority_then_history_and_latest_free(self):
        m = HistoryMap(1.,2.,10)
        a=self.source(); a[2,3]=1; a[1,1]=0
        m.update(1,self.pose,a,self.origin,1)
        b=self.source(); b[2,3]=0; b[3,3]=1
        m.update(2,self.pose,b,self.origin,1)
        actual=m.view(2,self.pose,b.shape,self.origin)
        self.assertEqual(actual[1,1],0)
        self.assertEqual(actual[2,3],0)
        self.assertEqual(actual[3,3],1)
        self.assertEqual(m.view(3,self.pose,b.shape,self.origin)[1,1],0)
        self.assertEqual(m.view(3.01,self.pose,b.shape,self.origin)[1,1],-1)
        self.assertTrue((m.view(4.01,self.pose,b.shape,self.origin)==-1).all())

    def test_rotation_without_interpolation_across_old_and_new_views(self):
        m=HistoryMap(1.,4.,12)
        a=self.source(); a[2,3]=1  # world (1.5, .5), after left 90: (.5,-1.5)
        m.update(1,self.pose,a,self.origin,"a")
        turn=(0.,0.,math.pi/2)
        m.update(2,turn,self.source(),self.origin,"a")
        view=m.view(2.5,turn,a.shape,self.origin)
        self.assertEqual(np.argwhere(view==1).tolist(),[[0,2]])
        np.testing.assert_array_equal(m.view(2.5,self.pose,a.shape,self.origin),a)

    def test_exiting_and_reentering_window_has_no_ring_ghost(self):
        m=HistoryMap(1.,10.,6.)
        g=self.source(); g[1,0]=1; g[1,3]=1
        m.update(0,self.pose,g,self.origin,7)
        empty=self.source()
        m.update(1,(3.,0.,0.),empty,self.origin,7)
        m.update(2,self.pose,empty,self.origin,7)
        actual=m.view(2,self.pose,g.shape,self.origin)
        self.assertEqual(actual[1,0],-1)
        self.assertEqual(actual[1,3],1)
        m.update(3,(0.,9.,0.),empty,self.origin,7)
        self.assertTrue((m.view(3,self.pose,g.shape,self.origin)==-1).all())

    def test_timestamp_order_generation_reset_and_idempotent_retry(self):
        m=HistoryMap(.5,.75,8)
        a=self.source(); a[2,1]=1
        m.update(9,self.pose,a,(-1.,-1.),("camera",1))
        m.update(9,self.pose,self.source(),(-1.,-1.),("camera",1))
        self.assertEqual(m.view(9,self.pose,a.shape,(-1.,-1.))[2,1],1)
        with self.assertRaises(ValueError):
            m.update(8,self.pose,a,(-1.,-1.),("camera",1))
        with self.assertRaises(ValueError):
            m.view(8,self.pose,a.shape,(-1.,-1.))
        m.update(.1,self.pose,self.source(),(-1.,-1.),("camera",2))
        self.assertTrue((m.view(.1,self.pose,a.shape,(-1.,-1.))==-1).all())
        m.reset()
        self.assertIsNone(m.epoch)

    def test_conservative_free_and_measured_occupied_overlap(self):
        a=self.source(); a[2,2]=0
        rotated=(.34,-.11,.35)
        for conservative in (True,False):
            m=HistoryMap(1.,5.,12,conservative_free=conservative)
            m.update(0,rotated,a,self.origin,1)
            # Exact local observation takes priority without committing guessed neighbouring space.
            self.assertEqual(m.view(0,rotated,a.shape,self.origin)[2,2],0)
            out=m.view(0,self.pose,a.shape,self.origin)
            self.assertEqual(bool((out==0).any()),not conservative)
        a[2,2]=1
        m=HistoryMap(1.,5.,12)
        m.update(0,rotated,a,self.origin,1)
        self.assertGreater(np.count_nonzero(m.view(0,self.pose,a.shape,self.origin)==1),1)

    def test_ring_is_bounded_and_input_array_is_not_retained(self):
        m=HistoryMap(.2,2.,2.)
        a=np.ones((512,512),np.int8)
        m.update(0,self.pose,a,(-50.,-50.),1)
        a.fill(0)
        self.assertEqual(m.view(0,self.pose,(1,1),(0.,0.))[0,0],1)
        self.assertEqual(m.view(0,self.pose,(1,1),(10.,10.))[0,0],-1)
        self.assertEqual(m._codes.size,100)
        self.assertLessEqual(m._last_frame[2].size,144)

    def test_shared_projection_matches_exact_overlap_at_rotated_frame_edges(self):
        rng = np.random.default_rng(5292)
        ys, xs = np.mgrid[-5:17, -4:19]
        for yaw in (0., math.pi/2, -math.pi/4, .21, 1e-10):
            for shift in (0., .5, .5+1e-10):
                c, s = math.cos(yaw), math.sin(yaw)
                u, v = c*xs-s*ys+shift, s*xs+c*ys+shift
                # A dense layer, edge contacts, and a layer with no obstacles.
                layers = [rng.integers(-1, 2, (11, 14), dtype=np.int8),
                          np.full((11, 14), -1, np.int8), np.zeros((11, 14), np.int8)]
                layers[1][0, 0] = layers[1][-1, -1] = 1
                expected = [_resample(lambda i,j: _in_frame(src, i, j), u, v, yaw, False)
                            for src in layers]
                for count in (1, 2, 3):
                    results = _resample_center_free(layers[:count], u, v, yaw, None)
                    for result, reference in zip(results, expected):
                        np.testing.assert_array_equal(result, reference)

    def test_interrupted_projection_never_returns_partial_layers(self):
        v, u = np.indices((160, 160), dtype=float) + .3
        src = np.ones((32, 32), dtype=np.int8)
        checks = iter((False, True))
        self.assertIsNone(_resample_center_free([src, src], u, v, .2, lambda: next(checks)))

    def test_paired_update_keeps_each_layers_time_and_duplicate_semantics(self):
        stable = HistoryMap(1., 12., 10., conservative_free=False)
        people = HistoryMap(1., .8, 10., conservative_free=False)
        wall = self.source()
        wall[1, 1] = 1
        person = self.source()
        person[2, 2] = 1
        stable.update(4., self.pose, wall, self.origin, 1)
        HistoryMap.update_layers(4., self.pose, ((stable, self.source()), (people, person)),
                                 self.origin, 1)
        for history, index in ((stable, (1, 1)), (people, (2, 2))):
            self.assertEqual(history.view(4., self.pose, wall.shape, self.origin)[index], 1)
        self.assertEqual(stable.view(5., self.pose, wall.shape, self.origin)[1, 1], 1)
        self.assertEqual(people.view(5., self.pose, person.shape, self.origin)[2, 2], -1)


if __name__=="__main__":
    unittest.main()
