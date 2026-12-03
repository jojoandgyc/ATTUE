"""Audit calculations must never convert partially unknown blocks to clear."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

spec=importlib.util.spec_from_file_location('recorded_exploration_audit',
    Path(__file__).resolve().parents[1]/'scripts/audit_recorded_exploration.py')
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class RecordedExplorationAuditTest(unittest.TestCase):
    def test_full_coverage_coarsening_preserves_unknown_and_all_measured_hits(self):
        cells=np.array([[0,0,-1,0,1,-1],[0,0,0,0,-1,-1]],np.int8)
        before=cells.copy()
        self.assertEqual(audit.downsample_full_coverage(cells).tolist(),[[0,-1,1]])
        np.testing.assert_array_equal(cells,before)

    def test_body_mask_matches_closed_rectangle_contact_in_original_axle_frame(self):
        shape=(160,150);origin=(-.5,-4.);res=.05
        mask=audit.body_mask(shape,origin,res)
        rr,cc=np.indices(shape)
        x0=origin[0]+cc*res;y0=origin[1]+rr*res
        expected=((x0+res>=-.15-1e-10)&(x0<=1.12+1e-10)
                  &(y0+res>=-.31-1e-10)&(y0<=.31+1e-10))
        self.assertGreater(mask.sum(),0)
        np.testing.assert_array_equal(mask,expected)
