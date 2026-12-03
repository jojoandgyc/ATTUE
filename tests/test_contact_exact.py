"""Differential checks against the frozen pre-optimization contact methods."""
import math
import unittest
from unittest.mock import patch
import warnings

import numpy as np

from attue import contact_native
from attue.evidence_retention import ContactRetention
from contact_reference import ReferenceContact


class ExactContactTests(unittest.TestCase):
    def pair(self,shape=(17,23),origin=(-.5,-.4)):
        a,b=ReferenceContact(origin=origin),ContactRetention(origin=origin)
        a.shape=b.shape=shape
        return a,b

    def equal(self,a,b,codes,pose):
        self.assertEqual(a._world_origin,b._world_origin)
        np.testing.assert_array_equal(a._world,b._world)
        np.testing.assert_array_equal(a._measured_at.view(np.uint64),b._measured_at.view(np.uint64))
        np.testing.assert_array_equal(a._output(codes,pose),b._output(codes,pose))

    def test_observe_and_output_exact_under_rotations_partial_clear_and_rolling(self):
        rng=np.random.default_rng(8421)
        for shape in ((1,1),(7,7),(17,23),(160,150)):
            a,b=self.pair(shape)
            for i in range(32):
                codes=rng.choice(np.array([-1,0,1],np.int8),size=shape,p=[.7,.27,.03])
                if i%8==0:codes.fill(-1)
                if i%8==1:codes.fill(0)
                if i%8==2:codes[0,0]=codes[-1,-1]=1
                yaw=(0.,math.pi/4,math.pi/2,math.pi,-math.pi,2*math.pi,.13,-.23)[i%8]
                pose=(float(rng.uniform(-14,14)),float(rng.uniform(-14,14)),yaw)
                a._observe(codes,10.+i*.05,pose)
                b._observe(codes,10.+i*.05,pose)
                self.equal(a,b,codes,pose)

    def test_near_aligned_thresholds_and_original_far_hit_times(self):
        rng=np.random.default_rng(2)
        a,b=self.pair((160,150))
        for r in (0,80,159):
            a._world[192+r//2,220]=b._world[192+r//2,220]=1
            a._measured_at[192+r//2,220]=b._measured_at[192+r//2,220]=5.
        for i,eps in enumerate((0.,1e-13,2e-12,-2e-12,1e-10,-1e-10,.024999999,.025000001)):
            codes=rng.choice(np.array([-1,0],np.int8),size=a.shape,p=[.85,.15])
            pose=(eps,eps,eps)
            a._observe(codes,10.+i*.05,pose);b._observe(codes,10.+i*.05,pose)
            self.equal(a,b,codes,pose)

    def test_huge_finite_projection_uses_reference_without_new_clamping(self):
        for world_size in (1e16,1e100):
            a,b=self.pair((7,7),origin=(-.15,-.15) if world_size==1e16 else (world_size,0.))
            a._world[192,192]=b._world[192,192]=1
            a._measured_at[192,192]=b._measured_at[192,192]=5.
            codes=np.zeros(a.shape,np.int8)
            if world_size==1e16:
                a._world_origin=b._world_origin=(world_size,-9.6)
                pose=(world_size,0.,.13)
            else:
                pose=(-math.cos(.13)*world_size,-math.sin(.13)*world_size,.13)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                a._observe(codes,10.,pose);b._observe(codes,10.,pose)
                self.equal(a,b,codes,pose)

    def test_missing_native_library_keeps_complete_python_state_and_output(self):
        a,b=self.pair()
        codes=np.zeros(a.shape,np.int8);codes[3,4]=1
        pose=(.013,-.007,.13)
        with patch.multiple(contact_native,observe_kernel=None,output_kernel=None):
            a._observe(codes,10.,pose);b._observe(codes,10.,pose)
            self.equal(a,b,codes,pose)

    def test_nonfinite_source_stamp_keeps_original_direct_method_contract(self):
        for stamp in (float('nan'),float('inf'),-float('inf')):
            a,b=self.pair();codes=np.full(a.shape,-1,np.int8);codes[3,4]=1
            pose=(.013,0.,.13)
            a._observe(codes,stamp,pose);b._observe(codes,stamp,pose)
            self.equal(a,b,codes,pose)

    def test_noncontiguous_or_aliasing_buffers_select_original_python(self):
        a,b=self.pair((7,7));codes=np.ones((7,14),np.int8)[:,::2]
        pose=(.013,0.,.13)
        self.assertFalse(contact_native.observe(codes,b._world,b._measured_at,b.origin,
            b._world_origin,b.resolution,pose,10.))
        self.assertIsNone(contact_native.output(codes,b._world,b.origin,b._world_origin,b.resolution,pose))
        a._observe(codes,10.,pose);b._observe(codes,10.,pose);self.equal(a,b,codes,pose)
        shared=np.zeros((384,384),np.uint8)
        self.assertFalse(contact_native.observe(shared.view(np.int8),shared,b._measured_at,
            b.origin,b._world_origin,b.resolution,pose,10.))

    def test_halfwidth_underflow_keeps_original_error_instead_of_silent_success(self):
        resolution=np.nextafter(0.,1.)
        a,b=ReferenceContact(origin=(0.,0.),resolution=resolution),ContactRetention(origin=(0.,0.),resolution=resolution)
        a.shape=b.shape=(7,7)
        codes=np.full((7,7),-1,np.int8);codes[3,3]=1
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            for store in (a,b):
                with self.assertRaisesRegex(ValueError,'source queries must fit'):
                    store._observe(codes,10.,(0.,0.,.13))


if __name__=='__main__':unittest.main()
