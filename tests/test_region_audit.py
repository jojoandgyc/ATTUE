import unittest
import numpy as np

from attue.region_audit import categorize, membership, polygon, roi_mask


class RegionAuditTests(unittest.TestCase):
    def test_digitized_coordinates_keep_vehicle_left_and_forward(self):
        body_xy=polygon()
        np.testing.assert_allclose(body_xy[0],[(501-349)/146,(330-129)/146])
        self.assertGreater(np.max(body_xy[:,1]),1.3)
        roi=roi_mask((160,150),np.array([-.5,-4.]),.05,body_xy)
        self.assertEqual(np.count_nonzero(roi),1152)
        self.assertTrue(roi[83,30])
        self.assertFalse(roi[80,10])

    def test_return_cell_and_double_raster_are_distinct(self):
        self.assertEqual(categorize(1,True,True),"current_measured")
        self.assertEqual(categorize(-1,True,True),"retained_historical_endpoint")
        self.assertEqual(categorize(-1,False,True),"source_square_only")
        self.assertEqual(categorize(-1,False,False),"two_raster_expansion_only")

    def test_time_matched_box_membership_does_not_include_background_by_default(self):
        uv=np.array([[.70,.70],[.19,.25],[.65,.30],[.81,.25]])
        np.testing.assert_array_equal(membership(uv,[]),[False]*4)
        np.testing.assert_array_equal(membership(uv,[(.55,.2,.8,.71)]),[True,False,True,False])


if __name__=="__main__":
    unittest.main()
