"""Map-only denoising must never hide a real current depth observation."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from attue import live_mapping as lm, perception as pc
from attue.evidence_retention import ContactRetention
from attue.latest_raw import PreparedGrid, _sweep
from attue.live_pointcloud import _points
from test_live_mapping import BINDING, H, MOUNT, W


MOUNT_NEAR=dict(MOUNT,map_near_filter=True,camera_x_m=.85,secondary_floor_witness_m=.12)


class Model:
    def motion(self,left,right):
        return 0.,0.


def _packet(depth,cap,stamp):
    clock=round(stamp*1e6)
    packet=lm.MappingInput(cap,1,clock,clock,stamp,stamp,np.zeros(depth.shape,np.uint8),depth,BINDING,())
    packet=replace(packet,prepared_layers=lm.prepare_current(packet,MOUNT_NEAR))
    return replace(packet,history_isolated=lm.prepare_history_candidates(packet,MOUNT_NEAR))


def _update(memory,packet,wheels):
    wheels.append((packet.depth_exposure_s,0.,0.,True))
    occupied,unresolved=memory.update(packet,tuple(wheels),Model())
    assert not unresolved
    return occupied


class MapDepthFilterTest(unittest.TestCase):
    def setUp(self):
        self.depth=np.zeros((H,W),np.uint16)
        self.depth[H//2,W//2]=250

    def test_isolated_short_burst_stays_current_then_does_not_leave_a_historical_hit(self):
        memory,wheels=ContactRetention(),[]
        for cap,stamp in enumerate((1.,1.034,1.067),10):
            packet=_packet(self.depth,cap,stamp)
            self.assertEqual(int(packet.history_isolated.sum()),1)
            np.testing.assert_array_equal(packet.prepared_layers[0],
                lm.prepare_current(packet,dict(MOUNT_NEAR,map_near_filter=False))[0])
            occupied=_update(memory,packet,wheels)
            self.assertEqual(memory.trace_pose(stamp)['isolated_history_result'],dict(held_cells=1,promoted_cells=0))
            hit=_sweep(PreparedGrid(packet,occupied=occupied),(0.,0.,0.),0.,0.,.1)
            self.assertEqual(str(hit),'measured_contact')
            self.assertEqual(hit.witness['source_cap'],cap)
        after=_packet(np.zeros_like(self.depth),13,1.10)
        self.assertFalse(_update(memory,after,wheels).any())
        self.assertTrue((after.prepared_layers[0]==-1).all())

    def test_sustained_aligned_hits_and_spatial_clusters_still_enter_history(self):
        memory,wheels=ContactRetention(),[]
        for cap,stamp in enumerate((1.,1.055,1.11),30):
            _update(memory,_packet(self.depth,cap,stamp),wheels)
        self.assertEqual(memory.trace_pose(1.11)['isolated_history_result'],dict(held_cells=0,promoted_cells=1))
        unknown=_packet(np.zeros_like(self.depth),33,1.16)
        occupied=_update(memory,unknown,wheels)
        self.assertTrue(occupied.any())
        row,col=np.argwhere(occupied)[0]
        self.assertEqual(memory.provenance(unknown,occupied).at(row,col),(32,1.11))
        cluster=self.depth.copy()
        cluster[H//2-2:H//2+3,W//2-2:W//2+3]=250
        fresh=_packet(cluster,10,1.)
        self.assertIsNone(fresh.history_isolated)
        memory,wheels=ContactRetention(),[]
        self.assertTrue(_update(memory,fresh,wheels).any())
        self.assertTrue(_update(memory,_packet(np.zeros_like(cluster),11,1.05),wheels).any())

    def test_unknown_interrupts_promotion_and_filter_does_not_clear_existing_occupancy(self):
        memory,wheels=ContactRetention(),[]
        _update(memory,_packet(self.depth,11,1.),wheels)
        _update(memory,_packet(np.zeros_like(self.depth),12,1.055),wheels)
        _update(memory,_packet(self.depth,13,1.11),wheels)
        self.assertFalse(_update(memory,_packet(np.zeros_like(self.depth),14,1.165),wheels).any())
        memory,wheels=ContactRetention(),[]
        hit=_packet(self.depth,20,2.)
        _update(memory,replace(hit,history_isolated=None),wheels)
        _update(memory,_packet(self.depth,21,2.05),wheels)
        end=_packet(np.zeros_like(self.depth),22,2.1)
        self.assertTrue(_update(memory,end,wheels).any())

    def test_cloud_drops_isolated_short_return_but_keeps_supported_short_and_far_returns(self):
        packet=_packet(self.depth,1,1.)
        self.assertEqual(len(_points(packet,dict(MOUNT_NEAR,map_near_filter=False),1,8.)),1)
        self.assertEqual(len(_points(packet,MOUNT_NEAR,1,8.)),0)
        depth=self.depth.copy()
        depth[H//2-1:H//2+2,W//2-1:W//2+2]=250
        depth[H//2+8,W//2]=350
        self.assertEqual(len(_points(_packet(depth,2,1.1),MOUNT_NEAR,1,8.)),10)

    def test_cached_floor_sampling_matches_measured_pixel_at_millimetre_boundaries(self):
        geom = pc.camera_geometry(BINDING, (H, W))
        values = pc._mount_parameters(MOUNT_NEAR)
        depths = np.random.default_rng(1349).choice(
            [0, 149, 150, 350, 20000, 20001, 65535], size=(H, W)).astype(np.uint16)
        heights = (.08, .12)
        for height in heights:
            _, y, x, metres = pc._floor_witness(geom, values, height)
            mm = np.floor(metres * 1000).astype(int)
            depths[y, x] = np.clip(mm + np.arange(len(y)) % 3 - 1, 0, 65535)
        for image in (depths, depths[:, ::-1]):
            expected = np.ones(pc.GRID_SHAPE, bool)
            for height in heights:
                cells, y, x, metres = pc._floor_witness(geom, values, height)
                measured = image[y, x]
                observed = np.zeros(pc.GRID_SHAPE, bool)
                observed.ravel()[cells] = ((measured >= 150) & (measured <= 20000)
                                           & (measured * .001 >= metres))
                expected &= observed
            np.testing.assert_array_equal(pc.floor_witness_mask(geom, values, heights, image), expected)

    def test_upper_clearance_ray_cannot_replace_lower_ray_or_floor(self):
        geom=pc.camera_geometry(BINDING,self.depth.shape)
        mount=dict(MOUNT_NEAR,pitch_down_deg=17.)
        values=pc._mount_parameters(mount)
        ys,xs=np.indices(self.depth.shape)
        ray=pc.registered_ray(xs,ys,geom)
        rays=np.concatenate((ray,np.ones((*self.depth.shape,1))),axis=-1)
        down=-(rays@pc._rotation(values[3],values[4]).T)[...,2]
        depth=np.zeros_like(self.depth)
        visible=down>.18
        depth[visible]=np.rint(values[2]/down[visible]*1000).astype(np.uint16)
        heights=pc.floor_witness_heights(mount,.035)
        self.assertEqual(heights,(.08,.12))
        single=pc.floor_witness_mask(geom,values,heights[:1],depth)
        dual=pc.floor_witness_mask(geom,values,heights,depth)
        self.assertFalse((dual&~single).any())
        grid=lm._current_layers(depth,geom,mount,())[0]
        with patch.object(lm.raster_native,'kernel',None):
            fallback=lm._current_layers(depth,geom,mount,())[0]
        np.testing.assert_array_equal(grid,fallback)
        np.testing.assert_array_equal(grid,pc.make_grid(depth,geom,mount))
        idx,py,px,_=pc._floor_witness(geom,values,heights[0])
        candidates=np.flatnonzero(grid.ravel()[idx]==0)
        self.assertGreater(len(candidates),0)
        i=candidates[len(candidates)//2]
        changed=depth.copy()
        changed[py[i],px[i]]=0
        self.assertFalse(pc.floor_witness_mask(geom,values,heights,changed).ravel()[idx[i]])
        out=lm._current_layers(changed,geom,mount,())[0]
        self.assertEqual(out.ravel()[idx[i]],-1)
