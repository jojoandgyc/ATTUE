"""Target pixel caching preserves the uncached rounded OpenCV K6 projection."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import math
import unittest

import numpy as np

from attue import perception as pc
from test_perception import binding,H,W


def uncached(depth,geom,rect):
    x,y,r,b = rect
    h,w = depth.shape
    x,y = max(0,int(x*w)),max(0,int(y*h))
    r,b = min(w,math.ceil(r*w)),min(h,math.ceil(b*h))
    if r<=x or b<=y:
        return np.empty((0,0),depth.dtype),x,y
    v,u = np.mgrid[y:b,x:r]
    mapped = pc.raw_to_registered(np.stack((u,v),axis=-1),geom)
    ok = np.isfinite(mapped).all(axis=-1) & (np.abs(mapped)<2**30).all(axis=-1)
    ij = np.rint(np.where(ok[...,None],mapped,0.)).astype(int)
    cols,rows = ij[...,0],ij[...,1]
    ok &= (cols>=0)&(rows>=0)&(cols<w)&(rows<h)
    values = np.zeros(ok.shape,depth.dtype)
    values[ok] = depth[rows[ok],cols[ok]]
    return values,x,y


class ProjectionCacheTest(unittest.TestCase):
    def setUp(self):
        self.geom = pc.camera_geometry(binding(),(H,W))
        self.depth = np.arange(H*W,dtype=np.uint16).reshape(H,W)
        pc._target_pixel_map.cache_clear()

    def check(self,depth,geom,rect):
        expected,x,y = uncached(depth,geom,rect)
        actual,u,v = pc._sample_raw_rect(depth,geom,rect)
        self.assertEqual((x,y),(u,v))
        np.testing.assert_array_equal(actual,expected)

    def test_partial_tiles_boundaries_and_invalid_pixels(self):
        geom = replace(self.geom,distortion=(-.34,.031,0.,0.,0.,0.,0.,0.))
        for rect in ((-.2,-.17,.6,.8),(.52,.08,1.2,1.1),(0.,0.,1.,1.),
                     (.37,.72,.38,.722),(1.01,.5,1.2,.7)):
            self.check(self.depth,geom,rect)
        self.assertTrue((pc._target_pixel_map(geom).indices < 0).any())

    def test_new_depth_source_and_changed_calibration_do_not_reuse_depth_values(self):
        rect = (.05,.15,.82,.98)
        self.check(self.depth,self.geom,rect)
        cache = pc._target_pixel_map(self.geom)
        flags = cache.ready.copy()
        self.check(self.depth[:,::-1],self.geom,rect)
        np.testing.assert_array_equal(flags,cache.ready)
        rotated = replace(self.geom,cx=self.geom.cx+2,fx=self.geom.fx*.92)
        self.check(self.depth,rotated,rect)
        self.assertIsNot(cache,pc._target_pixel_map(rotated))

    def test_concurrent_partial_tiles_always_observe_complete_tables(self):
        windows = [(n*.02,n*.01,.8+n*.015,.85+n*.01) for n in range(6)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda rect:self.check(self.depth,self.geom,rect),windows))


if __name__=="__main__":
    unittest.main()
