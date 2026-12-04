import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from attue import live_mapping as mapping, raster_native
from attue.evidence_map import person_contour_edges
from test_live_mapping import H, W, MOUNT, frame


class PersonEdgeRasterTests(unittest.TestCase):
    def setUp(self):
        self.depth = np.full((H, W), 3000, np.uint16)
        self.depth[120:346, 264:395] = 1600
        self.depth[236:246, 260:265] = 2000  # ambiguous surface just beside the torso
        self.packet = frame(1, self.depth, self.depth, boxes=((.4, .18, .68, .90),))

    def test_ambiguous_edge_only_changes_history_admission(self):
        original = mapping.prepare_current(self.packet, MOUNT)
        layers, evidence = mapping.prepare_current_with_edges(self.packet, MOUNT)
        self.assertIsNotNone(evidence)
        rows, cols = evidence.cells.T
        self.assertTrue((original[1][rows, cols] == 1).all())
        self.assertTrue((layers[1][rows, cols] == -1).all())
        self.assertTrue((layers[0][rows, cols] == 1).all())
        np.testing.assert_array_equal(layers[0], original[0])
        np.testing.assert_array_equal(layers[2], original[2])
        geom = mapping.pc.camera_geometry(self.packet.binding, self.depth.shape)
        ray = mapping.pc.registered_ray(262, 242, geom)
        point = mapping.pc.to_base(np.r_[ray, 1.]*2., MOUNT)
        self.assertTrue(np.isclose(evidence.points, point).all(axis=1).any())
        self.assertFalse(evidence.points.flags.writeable)
        with patch.object(raster_native, "kernel", None):
            reference, ref_evidence = mapping.prepare_current_with_edges(self.packet, MOUNT)
        for a, b in zip(layers, reference):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(evidence.points, ref_evidence.points)
        np.testing.assert_array_equal(evidence.cells, ref_evidence.cells)

    def test_background_can_be_omitted_without_changing_collision_or_edge_evidence(self):
        full, edge = mapping.prepare_current_with_edges(self.packet, MOUNT)
        self.assertGreater(len(full[3]), 0)
        for kernel in (raster_native.kernel, None):
            with patch.object(raster_native, "kernel", kernel):
                layers, actual = mapping.prepare_current_with_edges(
                    self.packet, MOUNT, collect_background=False)
            self.assertEqual(layers[3].shape, (0, 3))
            for a, b in zip(layers[:3], full[:3]):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(actual.cells, edge.cells)
            np.testing.assert_array_equal(actual.points, edge.points)

    def test_same_ground_cell_chair_leg_at_other_height_remains_static(self):
        _, edge = mapping.prepare_current_with_edges(self.packet, MOUNT)
        self.depth[358:366, 260:265] = 2000  # independent obstacle near floor
        layers, with_chair = mapping.prepare_current_with_edges(self.packet, MOUNT)
        rows, cols = edge.cells.T
        self.assertTrue((layers[1][rows, cols] == 1).all())
        self.assertIsNone(with_chair)
        for boxes in ((), None):
            packet = replace(self.packet, person_boxes=boxes)
            base = mapping.prepare_current(packet, MOUNT)
            with_edges, evidence = mapping.prepare_current_with_edges(packet, MOUNT)
            self.assertIsNone(evidence)
            for a, b in zip(base, with_edges):
                np.testing.assert_array_equal(a, b)

    def test_torso_backed_return_clipped_at_the_sensor_can_be_cleared_by_later_depth(self):
        from attue.person_edge_history import PersonEdgeHistory

        depth = np.full((H, W), 3000, np.uint16)
        depth[:340, 220:420] = 1500
        depth[2:28, 282:330] = 1000
        box = (.32, 2/H, .7, .94)
        packet = frame(1, depth, depth, boxes=(box,))
        layers, edge = mapping.prepare_current_with_edges(packet, MOUNT)
        geom = mapping.pc.camera_geometry(packet.binding, depth.shape)
        point = mapping.pc.to_base(np.r_[mapping.pc.registered_ray(304, 16, geom), 1.], MOUNT)
        rc = tuple(np.floor((point[:2] - mapping.ORIGIN)/mapping.pc.RESOLUTION).astype(int)[::-1])
        self.assertEqual((layers[0][rc], layers[1][rc]), (1, -1))
        self.assertTrue(np.isclose(edge.points, point).all(axis=1).any())

        history = PersonEdgeHistory(mapping.pc.RESOLUTION, .9, 12.)
        pose = (0., 0., 0.)
        history.update(1., 0, pose, np.array([point]))
        depth[2:28, 282:330] = 0
        self.assertEqual(len(history.update(1.1, 0, pose, None, depth=depth, geom=geom, mount=MOUNT)), 1)
        depth[2:28, 282:330] = 1500
        self.assertEqual(len(history.update(1.2, 0, pose, None, depth=depth, geom=geom, mount=MOUNT)), 0)
        self.assertEqual(history.cleared_count, 1)

        depth[2:28, 282:330] = 1000
        depth[390:400, 302:310] = 1000  # independently observed leg at the same XY
        layers, _ = mapping.prepare_current_with_edges(packet, MOUNT)
        self.assertEqual((layers[0][rc], layers[1][rc]), (1, 1))

        # A detection boundary away from the sensor rim cannot stand in for it.
        depth[2:28, 282:330] = 1500
        depth[102:128, 282:330] = 1000
        depth[390:400, 302:310] = 3000
        packet = replace(packet, person_boxes=((.32, 102/H, .7, .94),))
        layers, _ = mapping.prepare_current_with_edges(packet, MOUNT)
        self.assertEqual((layers[0][rc], layers[1][rc]), (1, 1))

    def test_single_background_speck_and_holes_do_not_form_edge_witness(self):
        person = np.zeros((12, 12), bool)
        person[4:8, 4:6] = True
        depth = np.where(person, 1.6, 0.)
        depth[5, 6] = 1.8
        depth[5, 8] = 3.
        windows = [(None, None, (slice(0, 12), slice(0, 12)))]
        self.assertIsNone(person_contour_edges(depth, person, windows))
        depth[6, 8] = 3.
        self.assertTrue(person_contour_edges(depth, person, windows)[5, 6])

    def test_clipped_contour_needs_two_inward_person_depths_on_same_surface(self):
        depth = np.zeros((12, 12))
        person = np.zeros(depth.shape, bool)
        depth[0:3, 3:7] = 1.
        person[1:3, 3:7] = True
        depth[0, 3] = .992  # observed end of a clipped person surface
        depth[0, 4] = .91   # independent thin object in front
        person[2, 5] = False
        depth[2, 6] = 0.
        expected = np.zeros(depth.shape, bool)
        expected[0, 3] = True
        windows = [(None, None, (slice(0, 12), slice(0, 12)))]
        for k in range(4):
            with self.subTest(k=k):
                edge = person_contour_edges(np.rot90(depth, k), np.rot90(person, k), windows)
                np.testing.assert_array_equal(edge, np.rot90(expected, k))

    def test_mask_pinhole_with_depth_is_surrounded_but_distinct_pin_is_static(self):
        depth = np.zeros((12, 12))
        person = np.zeros(depth.shape, bool)
        person[3:9, 3:9] = True
        depth[person] = 1.6
        person[4, 4] = person[7, 7] = False
        depth[4, 4] = 1.59  # measured between four same-surface sleeve samples
        depth[7, 7] = 1.52  # a small independent object at another range
        windows = [(None, None, (slice(0, 12), slice(0, 12)))]
        mask = person_contour_edges(depth, person, windows)
        expected = np.zeros(depth.shape, bool)
        expected[4, 4] = True
        np.testing.assert_array_equal(mask, expected)
        depth[4, 3] = 0.
        self.assertIsNone(person_contour_edges(depth, person, windows))

    def test_cuff_mask_gap_needs_measured_same_surface_on_every_side(self):
        # CAP46: three equally deep samples in an L inside a sloping cuff.
        body = np.zeros((12, 12), bool)
        body[2:10, 2:10] = True
        body[5, 6] = False
        body[6, 5:7] = False
        gap = np.zeros_like(body)
        gap[5, 6] = gap[6, 5:7] = True
        depth = np.zeros(body.shape)
        depth[body | gap] = 1.238
        depth[4, 5:7] += (.021, .026)
        windows = [(None, None, (slice(0, 12), slice(0, 12)))]
        for k in range(4):
            marked = person_contour_edges(np.rot90(depth, k), np.rot90(body, k), windows)
            np.testing.assert_array_equal(marked, np.rot90(gap, k))

        for case in ('open_leg', 'separate_surface', 'missing_depth', 'separate_pin'):
            with self.subTest(case=case):
                observed, mask = depth.copy(), body.copy()
                if case == 'open_leg':
                    mask[7:10, 5] = False  # thin object continues outside the silhouette
                elif case == 'separate_surface':
                    observed[4, 5:7] += .04  # one whole side at a different range
                elif case == 'missing_depth':
                    observed[5, 5] = 0.
                else:
                    observed[gap] -= .09  # independent foreground object
                self.assertIsNone(person_contour_edges(observed, mask, windows))

    def test_clipped_depth_run_requires_measured_continuity_and_stays_near_body(self):
        depth = np.zeros((16, 24))
        body = np.zeros(depth.shape, bool)
        # The mask has a genuine two-row anchor at column 5. Row 3 supplies
        # silhouette support where the sensor returned holes in rows 1 and 2.
        depth[0, 2:18] = 1.
        body[1:3, 5] = True
        body[3, 4:18] = True
        depth[body] = 1.
        windows = [(None, None, (slice(0, 16), slice(0, 24)))]

        def edge():
            return person_contour_edges(depth, body, windows, (100., 100.))[0]

        self.assertTrue(edge()[11])     # six centimetres from the reference
        self.assertFalse(edge()[12])    # same surface, beyond the metric bound
        self.assertFalse(edge()[3])     # thin adjacent object outside silhouette
        for divider in (0., np.nan, 1.09):
            with self.subTest(divider=divider):
                depth[0, 7] = divider
                self.assertTrue(edge()[6])
                self.assertFalse(edge()[7:12].any())
