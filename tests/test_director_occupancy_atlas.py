import math
import unittest

import numpy as np

from attue.occupancy_atlas import OccupancyAtlas


class OccupancyAtlasTest(unittest.TestCase):
    def setUp(self):
        self.atlas = OccupancyAtlas(.1, 8., 4.)
        self.origin = (0., 0.)
        self.shape = (2, 12)
        self.base = np.array([[0, 1, 0, 0], [0, 0, 0, 0]], dtype=np.int8)
        self.atlas.observe("atlas-a", 1, (0., 0., 0.), 1., (0., 0., 0.), self.base, self.origin)

    def test_known_map_survives_verified_new_local_origin(self):
        later = np.array([[-1, 0], [-1, 0]], dtype=np.int8)
        self.atlas.observe("atlas-a", 2, (.3, 0., 0.), 2., (0., 0., 0.), later, self.origin, linked=True)
        view = self.atlas.view(2., self.shape, self.origin)
        self.assertEqual(view[0, :5].tolist(), [0, 1, 0, 0, 0])
        self.assertEqual(self.atlas.view(9.1, self.shape, self.origin)[0, :5].tolist(), [-1, -1, -1, -1, 0])

    def test_no_verified_link_leaves_original_map_intact(self):
        with self.assertRaisesRegex(ValueError, "verified"):
            self.atlas.observe("atlas-a", 2, (.3, 0., 0.), 2., (0., 0., 0.), self.base, self.origin)
        self.assertEqual(self.atlas.view(2., self.shape, self.origin)[0, :4].tolist(), [0, 1, 0, 0])
        self.atlas.observe("atlas-b", 2, (.6, 0., 0.), 2., (0., 0., 0.), self.base, self.origin)
        self.assertEqual(self.atlas.view(2., self.shape, self.origin)[0, :10].tolist(),
                         [-1, -1, -1, -1, -1, -1, 0, 1, 0, 0])

    def test_rotation_moves_the_submap_without_refreshing_cells(self):
        self.atlas.observe("atlas-a", 1, (.2, 0., math.pi/2), 2., (0., 0., 0.),
                           np.full((2, 4), -1, dtype=np.int8), self.origin)
        view = self.atlas.view(2., (5, 4), self.origin)
        self.assertEqual(view[1, 1], 1)
        self.assertEqual(view[1, 0], 0)
        self.assertTrue((self.atlas.view(9.2, (5, 4), self.origin) == -1).all())


if __name__ == "__main__":
    unittest.main()
