import unittest
from unittest.mock import Mock, patch

import numpy as np

from attue import live_mapping as mapping, raster_native
from attue.live_frontend import LiveFrontend
from test_live_mapping import BINDING, H, W, MOUNT
import test_live_sensor


class DepthDeliveryTests(unittest.TestCase):
    def test_box_edge_limb_needs_background_and_independent_wall_in_same_cell_survives(self):
        geom=mapping.pc.camera_geometry(BINDING,(H,W))
        box=((.4,.2,.6,.85),)
        depth=np.full((H,W),3000,np.uint16)
        depth[160:320,265:380]=1600  # central torso
        depth[200:225,246:300]=1600  # extends ten pixels past the left box edge
        def point(u,v):
            return mapping.pc.to_base(np.r_[mapping.pc.registered_ray(u,v,geom),1.]*1.6,MOUNT)

        hand,wall=point(246,210),point(246,268)
        def cell(p):
            return tuple(np.floor((p[:2]-mapping.ORIGIN)/mapping.pc.RESOLUTION).astype(int)[::-1])
        self.assertEqual(cell(hand),cell(wall))

        def check(expected_static, hand_in_background, wall_in_background):
            native=mapping._current_layers(depth,geom,MOUNT,box)
            with patch.object(raster_native,"kernel",None):
                reference=mapping._current_layers(depth,geom,MOUNT,box)
            for a,b in zip(native,reference):
                np.testing.assert_array_equal(a,b)
            current,static,dynamic,bg=native
            rc=cell(hand)
            self.assertEqual((current[rc],static[rc]),(1,expected_static))
            self.assertEqual(np.all(np.isclose(bg,hand,atol=1e-9),axis=1).any(),hand_in_background)
            self.assertEqual(np.all(np.isclose(bg,wall,atol=1e-9),axis=1).any(),wall_in_background)
            return dynamic[rc]

        self.assertTrue(check(-1,False,False))
        depth[258:275,246:249]=1600  # same plan-view position, disconnected in depth image
        self.assertTrue(check(1,False,True))
        depth[258:275,246:249]=3000
        for outside in (0,1600):
            with self.subTest(outer_depth=outside):
                depth[200:225,210:246]=outside  # missing evidence or a continuing wall
                check(1,True,False)

    def test_reaching_hand_and_disconnected_foreground_have_different_history(self):
        geom = mapping.pc.camera_geometry(BINDING, (H, W))
        box = ((.32, .14, .70, .94),)
        depth = np.full((H, W), 3000, np.uint16)
        depth[125:310, 265:345] = 1700
        for col in range(335, 386):
            depth[172:195, col] = 1700 - 12*(col-335)
        depth[158:195, 385:405] = 1100
        depth[205:245, 223:242] = 1100  # same range, separate object

        def cell(px, py):
            ray = mapping.pc.registered_ray(px, py, geom)
            point = mapping.pc.to_base(np.r_[ray, 1.] * depth[py,px]*.001, MOUNT)
            return (int(np.floor((point[1]-mapping.pc.Y_MIN)/mapping.pc.RESOLUTION)),
                    int(np.floor((point[0]-mapping.pc.X_MIN)/mapping.pc.RESOLUTION)))

        hand, object_, wall = cell(396,178), cell(232,220), cell(422,238)
        for connected in (True, False):
            if not connected:
                depth[172:195, 352:360] = 0
            current, static, dynamic, _ = mapping._current_layers(depth, geom, MOUNT, box)
            self.assertEqual(current[hand], 1)
            self.assertEqual(dynamic[hand], connected)
            self.assertEqual(static[hand], -1 if connected else 1)
            for obstacle in (object_, wall):
                self.assertEqual((current[obstacle], static[obstacle]), (1, 1))

    def test_hand_in_front_of_chest_stays_occupied_without_seeding_a_static_wall(self):
        geom = mapping.pc.camera_geometry(BINDING, (H, W))
        box = ((.32, .12, .70, .94),)
        depth = np.full((H, W), 3000, np.uint16)
        depth[90:334, 240:420] = 1500
        depth[140:172, 296:340] = 1000  # measured hand, separated from the chest in Z
        depth[138:140, 310:328] = 0  # missing pixels on part of its upper boundary
        ray = mapping.pc.registered_ray(318, 154, geom)
        point = mapping.pc.to_base(np.r_[ray, 1.], MOUNT)
        rc = tuple(np.floor((point[:2] - mapping.ORIGIN) / mapping.pc.RESOLUTION).astype(int)[::-1])

        raw, static, dynamic, _ = mapping._current_layers(depth, geom, MOUNT, box)
        self.assertEqual((raw[rc], static[rc], dynamic[rc]), (1, -1, True))
        with_second_surface = depth.copy()
        with_second_surface[390:402, 314:324] = 1000  # same ground cell, lower height
        raw, static, dynamic, _ = mapping._current_layers(with_second_surface, geom, MOUNT, box)
        self.assertEqual((raw[rc], static[rc], dynamic[rc]), (1, 1, True))
        missing_edges = depth.copy()
        missing_edges[132:140, 292:344] = 0
        missing_edges[140:176, 288:296] = 0
        raw, static, dynamic, _ = mapping._current_layers(missing_edges, geom, MOUNT, box)
        self.assertEqual((raw[rc], static[rc], dynamic[rc]), (1, 1, False))
        # A completed observation with the person gone is independent evidence
        # that an object remaining in that position can enter the static map.
        raw_without_person, static, _, _ = mapping._current_layers(depth, geom, MOUNT, ())
        self.assertEqual((raw_without_person[rc], static[rc]), (1, 1))

        # A panel extends beyond the torso. Even its portion directly in
        # front of the chest must remain static when seen as one component.
        depth[155:350, 298:305] = 1000
        raw, static, _, _ = mapping._current_layers(depth, geom, MOUNT, box)
        self.assertEqual((raw[rc], static[rc]), (1, 1))

    @unittest.skipIf(raster_native.kernel is None, "optional native depth raster not built")
    def test_native_and_reference_classify_same_samples_without_changing_depth(self):
        # Person labels can overlap static objects and one another. Unknown
        # masks and a real completed empty mask carry different semantics.
        rng = np.random.default_rng(393)
        raw = rng.choice([0, 149, 150, 1125, 1200, 1275, 4000, 12000, 20000, 20001],
                         size=(H, W)).astype(np.uint16)
        raw[H//4:H//2, W//4:W//2] = 1050
        geom = mapping.pc.camera_geometry(BINDING, raw.shape)
        mount = dict(MOUNT, pitch_down_deg=16.1, roll_indicator_deg=-1.24)
        boxes = ((0., .05, .45, .85), (.22, .22, .68, .97), (.94, 0., 1., .2))
        # Reversed columns and a big-endian array check the Python input
        # conversion/validation separately from the native buffer ABI.
        cases = [(raw[:, ::-1], None), (np.asfortranarray(raw), ()), (raw, boxes)]
        for depth, people in cases:
            with self.subTest(people=people):
                with patch.object(raster_native, "kernel", None):
                    reference = mapping._current_layers(depth, geom, mount, people)
                actual = mapping._current_layers(depth, geom, mount, people)
                for a, b in zip(reference, actual):
                    np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            mapping._current_layers(raw.astype(">u2"), geom, mount, ())

    def test_only_published_results_wake_navigation_and_poll_consumes_notification(self):
        fixture = test_live_sensor.LiveSensorTest()
        fixture.setUp()
        frontend = LiveFrontend(fixture.hub, fixture.hub.mount, Mock(), clock=lambda:10.1)
        frontend._grid()
        frontend._people()
        self.assertFalse(frontend.updated.is_set())
        fixture.frame(1,10.)
        frontend._grid()
        self.assertTrue(frontend.updated.is_set())
        self.assertEqual([p.cap for p in frontend.poll().frames], [1])
        self.assertFalse(frontend.updated.is_set())
        fixture.person(1,10.)
        frontend._people()
        self.assertTrue(frontend.updated.is_set())
        self.assertEqual([p.cap for p in frontend.poll().people], [1])
        self.assertFalse(frontend.updated.is_set())

class HistoryDeliveryTests(unittest.TestCase):
    def test_mixed_person_and_obstacle_cell_survives_person_timeout_until_observed_free(self):
        from attue.unified_routes import RouteMap, _MapHistory
        from dataclasses import replace

        occupied = np.full((10, 10), -1, np.int8)
        occupied[2,2] = 1
        unknown = np.full_like(occupied, -1)
        dynamic = occupied == 1
        frame = RouteMap(occupied, (0.,0.), .1, (0.,0.,0.), 1., 1, occupied, dynamic)
        history = _MapHistory(.1)
        history.update(frame, (1,0), 1)
        # Person-only at the same location neither proves free space nor
        # refreshes the wall. Neither do depth holes after the person leaves.
        history.update(replace(frame, stamp=1.3, cap=2, static=unknown), (1,0), 2)
        lost = replace(frame, stamp=2.3, cap=3, cells=unknown, static=unknown, dynamic=None)
        out = history.update(lost, (1,0), 3)
        self.assertTrue(np.any(out.cells==1))
        clear = unknown.copy()
        clear[2,2] = 0
        out = history.update(replace(lost, stamp=2.5, cap=4, cells=clear, static=clear), (1,0), 4)
        self.assertFalse(np.any(out.cells==1))

    def test_rotated_floor_candidates_match_full_evidence_query(self):
        shape=mapping.pc.GRID_SHAPE
        store=mapping._FreeSources(mapping.ORIGIN, mapping.pc.RESOLUTION, 5.)
        for cap, pose in [(1,(.2,-.3,.32)),(2,(-.1,.2,-.13)),(3,(0.,.2,.1))]:
            grid=np.full(shape, -1, np.int8)
            if cap==1:
                grid[70:87,14:34]=0
            if cap==2:
                grid[72:81,18:28]=1  # a source with no clear cells still vetoes older floor
            store.add(cap, 1, cap*.2, pose, grid)
        cells=np.argwhere(mapping._NEAR)
        kw=dict(epoch=1, stamp=.65, pose=(.03,-.04,-.1))
        expected,_=store.query(cells,**kw)
        self.assertTrue((expected==0).any())
        self.assertTrue((expected==1).any())
        np.testing.assert_array_equal(store.recover(cells,**kw),cells[expected==0])

    def test_depth_clearance_results_stay_with_original_sources(self):
        from types import SimpleNamespace
        hist=mapping._StaticHistory()
        shape=mapping.pc.GRID_SHAPE
        grid=np.full(shape, -1, np.int8)
        geom=mapping.pc.camera_geometry(BINDING, (H,W))
        # A later image sees through only the central old endpoints.
        cam=np.array([[-.4,0.,1.], [0.,0.,1.], [.4,0.,1.], [.5,0.,1.]])
        world=mapping.pc.to_base(cam, MOUNT)
        old_groups=[world[[0,1]],world[[1,2,3]]]
        for pts in old_groups:
            hist.hits.append(mapping.Hits(0., (0.,0.,0.), pts, mapping.voxel_keys(pts,.05),
                                          np.array([True]*len(pts))))
        depth=np.zeros((H,W), np.uint16)
        depth[H//2-5:H//2+6,W//2-5:W//2+6]=2000
        pkt=SimpleNamespace(cap=1,depth_mm=depth,depth_exposure_s=.5)
        with patch.object(mapping, "cleared_by_depth", wraps=mapping.cleared_by_depth) as clears:
            hist.merge(pkt, (0.,0.,0.), 1, grid, grid.copy(), np.zeros(shape,bool),
                       np.empty((0,3)), geom, MOUNT)
            self.assertEqual(clears.call_count,1)
        np.testing.assert_array_equal(hist.hits[0].points, old_groups[0][[0]])
        np.testing.assert_array_equal(hist.hits[1].points, old_groups[1][[1,2]])
