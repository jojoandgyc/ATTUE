"""Verified placement must retain quarantined measurements without refreshing them."""
import unittest

import numpy as np

from attue.occupancy_atlas import OccupancyAtlas


class AtlasMigrationTest(unittest.TestCase):
    def setUp(self):
        self.origin=(-1.,-1.)
        self.wall=np.ones((35,40),np.int8)
        self.unknown=np.full(self.wall.shape,-1,np.int8)
        self.world=OccupancyAtlas(.05,8.,12.)
        self.world.observe('world',(1,1),(0.,0.,0.),1.,(0.,0.,0.),
                           np.zeros((1,1),np.int8),(0.,0.))
        self.provisional=OccupancyAtlas(.05,8.,12.)
        self.provisional.observe('unlinked',(1,2),(0.,0.,0.),2.,(0.,0.,0.),
                                 self.wall,self.origin)

    def adopt(self,**kwargs):
        options=dict(map_id='world',reference_epoch=(1,1),verified=True)
        options.update(kwargs)
        return self.world.adopt_epoch(self.provisional,(1,2),(0.,0.,0.),**options)

    def test_1400_measured_wall_cells_survive_link_then_unknown_without_time_refresh(self):
        history=self.provisional.layers[1,2].grid
        codes=history._codes.copy();times=history._times.copy()
        window=history._window;last_frame=history._last_frame
        adopted=self.adopt()
        self.assertIs(adopted,history)
        self.assertIs(self.world.layers[1,2].grid,history)
        self.assertIs(history._last_frame,last_frame)
        self.assertEqual(history._window,window)
        self.assertEqual(history.latest_stamp,2.)
        np.testing.assert_array_equal(history._codes,codes)
        np.testing.assert_array_equal(history._times,times)
        self.assertFalse(self.provisional.layers)
        self.assertIsNone(self.provisional.epoch)
        self.world.observe('world',(1,2),(0.,0.,0.),3.,(0.,0.,0.),
                           self.unknown,self.origin,linked=True)
        self.assertEqual(int((self.world.view(3.,self.wall.shape,self.origin)==1).sum()),1400)
        np.testing.assert_array_equal(history._times,times)
        self.assertEqual(set(history._times[history._codes==1]),{2.})
        self.assertTrue((self.world.view(10.1,self.wall.shape,self.origin)==-1).all())

    def test_placement_transform_changes_without_resampling_original_ring(self):
        history=self.provisional.layers[1,2].grid
        # A shifted rolling window and last raw-frame cache must both survive.
        history.update(2.5,(7.1,0.,0.),self.wall,self.origin,(1,2))
        self.provisional.last_stamp=2.5
        before=(history._codes.copy(),history._times.copy(),history._window,history._last_frame)
        result=self.world.adopt_epoch(self.provisional,(1,2),(1.25,-.5,.4),
            map_id='world',reference_epoch=(1,1),verified=True)
        self.assertIs(result,history)
        self.assertEqual(self.world.layers[1,2].map_from_odom,(1.25,-.5,.4))
        self.assertEqual(history._window,before[2])
        self.assertIs(history._last_frame,before[3])
        np.testing.assert_array_equal(history._codes,before[0])
        np.testing.assert_array_equal(history._times,before[1])

    def test_adoption_preserves_four_layer_bound(self):
        for epoch in (2,3,4):
            self.world.observe('world',(1,epoch),(0.,0.,0.),1.+epoch*.1,
                (0.,0.,0.),np.zeros((1,1),np.int8),(0.,0.),linked=True)
        self.provisional=OccupancyAtlas(.05,8.,12.)
        self.provisional.observe('unlinked',(1,5),(0.,0.,0.),2.,(0.,0.,0.),
            self.wall,self.origin)
        self.world.adopt_epoch(self.provisional,(1,5),(0.,0.,0.),map_id='world',
            reference_epoch=(1,4),verified=True)
        self.assertEqual(list(self.world.layers),[(1,2),(1,3),(1,4),(1,5)])

    def test_unverified_wrong_world_or_reference_cannot_bridge_identity(self):
        for options in ({'verified':False},{'verified':1},{'map_id':None},
                        {'map_id':'another-world'},{'reference_epoch':None}):
            with self.subTest(options=options):
                original=self.provisional.layers[1,2].grid
                with self.assertRaises(ValueError):
                    self.adopt(**options)
                self.assertEqual(list(self.world.layers),[(1,1)])
                self.assertIs(self.provisional.layers[1,2].grid,original)
                self.assertEqual(self.world.last_stamp,1.)

    def test_unknown_destination_and_wrong_source_epoch_reject_without_mutation(self):
        unknown=OccupancyAtlas(.05,8.,12.)
        with self.assertRaises(ValueError):
            unknown.adopt_epoch(self.provisional,(1,2),(0.,0.,0.),map_id=None,
                reference_epoch=(1,1),verified=True)
        with self.assertRaises(ValueError):
            self.world.adopt_epoch(self.provisional,(1,3),(0.,0.,0.),map_id='world',
                reference_epoch=(1,1),verified=True)
        self.assertIsNotNone(self.provisional.layers.get((1,2)))
        self.assertEqual(list(self.world.layers),[(1,1)])

    def test_verified_external_reference_can_initialize_an_evicted_destination(self):
        destination=OccupancyAtlas(.05,8.,12.)
        history=self.provisional.layers[1,2].grid
        destination.adopt_epoch(self.provisional,(1,2),(0.,0.,0.),map_id='world',
            reference_epoch=(1,1),verified=True)
        self.assertEqual(destination.map_id,'world')
        self.assertEqual(list(destination.layers),[(1,2)])
        self.assertIs(destination.layers[1,2].grid,history)
        self.assertEqual(history.latest_stamp,2.)
        self.assertEqual(int((destination.view(2.,self.wall.shape,self.origin)==1).sum()),1400)

    def test_incompatible_lifetimes_cannot_refresh_imported_measurements(self):
        self.provisional.ttl=80.
        with self.assertRaises(ValueError):
            self.adopt()
        self.assertIn((1,2),self.provisional.layers)
        self.assertNotIn((1,2),self.world.layers)

    def test_verified_reference_survives_four_layer_cache_eviction(self):
        # Geometry was actually proven against epoch1; the occupancy cache is
        # allowed to retain only four more recent layers independently of that
        # backend proof. Discarding its old raster must not reject the bridge.
        for epoch in (2,3,4,5):
            self.world.observe('world',(1,epoch),(0.,0.,0.),float(epoch),
                (0.,0.,0.),np.zeros((1,1),np.int8),(0.,0.),linked=True)
        self.assertNotIn((1,1),self.world.layers)
        source=OccupancyAtlas(.05,8.,12.)
        source.observe('private',(1,6),(0.,0.,0.),6.,(0.,0.,0.),self.wall,self.origin)
        ring=source.layers[1,6].grid
        before=ring._times.copy()
        adopted=self.world.adopt_epoch(source,(1,6),(0.,0.,0.),map_id='world',
            reference_epoch=(1,1),verified=True)
        self.assertIs(adopted,ring)
        self.assertEqual(list(self.world.layers),[(1,3),(1,4),(1,5),(1,6)])
        np.testing.assert_array_equal(ring._times,before)
        self.assertEqual(int((self.world.view(6.,self.wall.shape,self.origin)==1).sum()),1400)
        self.assertEqual(set(ring._times[ring._codes==1]),{6.})


if __name__=='__main__':
    unittest.main()
