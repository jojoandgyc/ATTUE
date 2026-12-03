"""Scoped immutable global hints; no devices and no control-side file loads."""
from dataclasses import replace
import json
import math
from pathlib import Path
import pickle
import time
from queue import Empty
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from attue.live_graph import LiveGraph
from attue.map_snapshot import (MapSnapshot, MAX_POINTS, from_keyframes,
    map_points_to_odom, map_xy_to_odom, occupied_hints_odom)


class MemoryQueue:
    def __init__(self, *items):
        self.items = list(items)
    def get_nowait(self):
        if not self.items:
            raise Empty
        return self.items.pop(0)


class MapSnapshotTest(unittest.TestCase):
    def snapshot(self, **change):
        args = dict(session_id="session-1", submap_id="g1-e2-sub1", frame_id="g1-e2-sub1",
            generation=1, epoch=(1, 2), revision=3, source_cap=7, source_stamp=10.,
            published_at=10.2, T_map_from_odom=np.eye(4),
            static_points_map=np.array([[2., 0., .5], [3., 0., 0.], [4., 0., 2.]]),
            keyframes=3, visual_edges=0, confidence="odometry_only")
        args.update(change)
        return MapSnapshot(**args)

    def test_snapshot_owns_immutable_arrays_even_after_multiprocessing_pickle(self):
        source = np.array([[2., 0., .5]])
        transform = np.eye(4)
        snapshot = self.snapshot(static_points_map=source, T_map_from_odom=transform)
        source[:] = -5
        transform[0, 3] = 10
        for item in (snapshot, pickle.loads(pickle.dumps(snapshot))):
            self.assertEqual(item.static_points_map[0, 0], 2.)
            self.assertEqual(item.T_map_from_odom[0, 3], 0.)
            for array in (item.static_points_map, item.T_map_from_odom):
                self.assertFalse(array.flags.writeable)
                with self.assertRaises(ValueError):
                    array.setflags(write=True)

    def test_transform_inverse_and_axis_direction_use_full_se3(self):
        transform = np.array([[0., -1., 0., 4.], [1., 0., 0., 5.],
                              [0., 0., 1., .1], [0., 0., 0., 1.]])
        snapshot = self.snapshot(T_map_from_odom=transform)
        point = np.array([[2., 3., .5]])
        mapped = point @ transform[:3, :3].T + transform[:3, 3]
        np.testing.assert_allclose(map_points_to_odom(snapshot, mapped,
            generation=1, epoch=(1, 2)), point)
        np.testing.assert_allclose(map_xy_to_odom(snapshot, mapped[0, :2], map_z=.6,
            generation=1, epoch=(1, 2)), point[0, :2])

    def test_other_epoch_generation_session_or_submap_has_no_implicit_bridge(self):
        snapshot = self.snapshot()
        for kwargs in (dict(generation=2, epoch=(2, 2)), dict(generation=1, epoch=(1, 3)),
                       dict(generation=1, epoch=(1, 2), session_id="other-session"),
                       dict(generation=1, epoch=(1, 2), submap_id="other-submap"),
                       dict(generation=1, epoch=(1, 2), frame_id="other-frame")):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    occupied_hints_odom(snapshot, **kwargs)

    def test_sparse_points_only_offer_positive_height_filtered_hints(self):
        snapshot = self.snapshot()
        np.testing.assert_array_equal(occupied_hints_odom(snapshot,
            generation=1, epoch=(1, 2)), [[2., 0.]])
        self.assertFalse(hasattr(snapshot, "free_cells"))
        self.assertFalse(hasattr(snapshot, "clearance"))
        empty = self.snapshot(static_points_map=np.empty((0, 3)))
        self.assertEqual(occupied_hints_odom(empty, generation=1, epoch=(1, 2)).shape, (0, 2))

    def test_malformed_transform_scope_or_unbounded_payload_rejected(self):
        reflection = np.diag([-1., 1., 1., 1.])
        for kwargs in (dict(T_map_from_odom=reflection), dict(T_map_from_odom=np.zeros((4, 4))),
                       dict(epoch=(2, 2)), dict(source_stamp=10.3),
                       dict(static_points_map=np.zeros((MAX_POINTS+1, 3))),
                       dict(visual_edges=1), dict(static_points_map=[[math.nan, 0., 0.]])):
            with self.subTest(kwargs=tuple(kwargs)):
                with self.assertRaises(ValueError):
                    self.snapshot(**kwargs)

    def test_keyframe_snapshot_transforms_static_points_and_bounds_sampling(self):
        frame = SimpleNamespace(cap=31, points=np.arange(90000, dtype=float).reshape(-1, 3)/100.)
        pose = np.eye(4)
        pose[0, 3] = 3.
        snapshot = from_keyframes([frame], [pose], session_id="s", submap_id="sub",
            epoch=(1, 2), source_stamp=10., published_at=10.1, correction=np.eye(4),
            max_points=64)
        self.assertLessEqual(len(snapshot.static_points_map), 64)
        self.assertGreaterEqual(snapshot.static_points_map[:, 0].min(), 3.)
        self.assertEqual(snapshot.source_cap, 31)
        self.assertEqual(snapshot.confidence, "odometry_only")

    def test_snapshot_poll_keeps_keyframe_even_when_last_status_is_diagnostic(self):
        client = LiveGraph(".", {})
        self.addCleanup(client.close)
        snapshot = self.snapshot()
        scope = (snapshot.session_id, snapshot.submap_id, snapshot.epoch)
        # No child is started, and the real multiprocessing queues stay unused.
        with patch.object(client, "_output", MemoryQueue(
                dict(status="keyframe", _map_scope=scope, _map_snapshot=snapshot),
                dict(status="between_keyframes", _map_scope=scope))):
            self.assertEqual(client.poll(), {"status": "between_keyframes"})
        with patch("pathlib.Path.open", side_effect=AssertionError("consumer file I/O")):
            self.assertIs(client.latest_snapshot(), snapshot)

    def test_new_submap_invalidates_old_cache_before_first_usable_keyframe(self):
        client = LiveGraph(".", {})
        self.addCleanup(client.close)
        snapshot = self.snapshot()
        scope = (snapshot.session_id, snapshot.submap_id, snapshot.epoch)
        new_scope = (snapshot.session_id, "g1-e3-sub2", (1, 3))
        with patch.object(client, "_output", MemoryQueue(
                dict(status="keyframe", _map_scope=scope, _map_snapshot=snapshot),
                dict(status="insufficient_static_features", _map_scope=new_scope))):
            client.poll()
        self.assertIsNone(client.latest_snapshot())

    def test_real_archived_graph_points_can_be_loaded_in_offline_adapter(self):
        root = Path("/home/topeet/Desktop/ATTUE/runs/run_20261123_111804_11b61d84/slam")
        files = sorted(root.glob("session-*/*/graph.json"))
        if not files:
            self.skipTest("original111804 archive unavailable")
        file = files[0]
        meta = json.loads(file.read_text())
        updates = [json.loads(line) for line in (file.parent/"updates.jsonl").read_text().splitlines()]
        with np.load(file.parent/"map.npz", allow_pickle=False) as saved:
            offsets, caps, poses = saved["offsets"], saved["caps"], saved["poses"]
            frames = [SimpleNamespace(cap=int(cap), points=saved["points"][offsets[i]:offsets[i+1]])
                      for i, cap in enumerate(caps)]
        last = next(item for item in reversed(updates) if item["cap"] == int(caps[-1]))
        snapshot = from_keyframes(frames, poses, session_id=file.parent.parent.name,
            submap_id=file.parent.name, epoch=tuple(meta["epoch"]), source_stamp=last["stamp"],
            published_at=last["stamp"], correction=meta["T_map_from_odom"],
            visual_edges=len(meta["visual_constraints"]))
        self.assertEqual(snapshot.source_cap, int(caps[-1]))
        self.assertGreater(len(snapshot.static_points_map), 0)
        self.assertEqual(snapshot.confidence, "odometry_only")
        self.assertTrue(snapshot.matches(snapshot.generation, snapshot.epoch))

    def test_spawned_worker_publishes_immutable_snapshot_and_invalidates_on_new_epoch(self):
        import tempfile
        import test_live_graph as graph_fixtures
        if graph_fixtures.graph is None:
            self.skipTest("OpenCV and SciPy backend unavailable")
        rng = np.random.default_rng(41)
        image = rng.integers(0, 256, (240, 320), dtype=np.uint8)
        depth = np.full((480, 640), 2000, np.uint16)
        with tempfile.TemporaryDirectory() as folder:
            client = LiveGraph(folder, graph_fixtures.MOUNT).start()
            try:
                for cap, epoch, boxes in ((1, 2, ()), (2, 3, ((0., 0., 1., 1.),))):
                    common = dict(cap=cap, camera_generation=1, color_device_us=cap*1_000_000,
                        depth_device_us=cap*1_000_000, color_exposure_s=float(cap),
                        depth_exposure_s=float(cap))
                    packet = SimpleNamespace(**common, image=image, depth_mm=depth,
                        person_boxes=boxes, binding=graph_fixtures.binding(640, 480))
                    mapped = SimpleNamespace(**common, epoch=epoch, color_pose=(0., 0., 0.),
                                             quality="tracking")
                    self.assertTrue(client.submit(packet, mapped))
                    until = time.monotonic()+10.
                    while time.monotonic() < until:
                        status = client.poll()
                        if status and status.get("cap") == cap:
                            break
                        time.sleep(.005)
                    else:
                        self.fail("background snapshot acknowledgement timed out")
                    if cap == 1:
                        snapshot = client.latest_snapshot()
                        self.assertIsInstance(snapshot, MapSnapshot)
                        self.assertEqual(snapshot.epoch, (1, 2))
                        self.assertGreater(len(snapshot.static_points_map), 0)
                        self.assertFalse(snapshot.static_points_map.flags.writeable)
                    else:
                        self.assertEqual(status["status"], "insufficient_static_features")
                        self.assertIsNone(client.latest_snapshot())
            finally:
                client.close(5.)
            self.assertEqual(client._process.exitcode, 0)


if __name__ == "__main__":
    unittest.main()
