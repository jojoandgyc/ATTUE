"""Local epoch declarations from real CPU RGB-D mapping results; no devices."""
from dataclasses import FrozenInstanceError, replace
import gc
import math
import pickle
from types import SimpleNamespace
import unittest
import weakref

import cv2
import numpy as np

from attue.live_handoff import CurrentView
from attue.live_mapping import LocalMapper, MappingResult
from attue.local_odometry import LocalOdometryFrames, LocalOdometrySnapshot
from attue.map_snapshot import MapSnapshot, map_xy_to_odom, occupied_hints_odom
from test_live_mapping import H, W, MOUNT, frame


class LocalOdometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = cv2.getNumThreads()
        cv2.setNumThreads(1)
        texture = cv2.GaussianBlur(np.random.default_rng(23).integers(
            0, 256, (H, W), dtype=np.uint8), (3, 3), .7)
        depth = np.full((H, W), 2000, np.uint16)
        mapper = LocalMapper(MOUNT, clock=lambda: 20., visual_only=True)
        cls.initial = mapper.process(frame(1, texture, depth))
        cls.packet = frame(2, texture, depth)
        cls.good = mapper.process(cls.packet)
        cls.lost = mapper.process(frame(3, np.zeros_like(texture), depth))
        mapper.process(frame(4, texture, depth))
        cls.recovered = mapper.process(frame(5, texture, depth))
        cls.new_generation_initial = mapper.process(frame(1, texture, depth, gen=2))
        cls.new_generation = mapper.process(frame(2, texture, depth, gen=2))
        for result in (cls.good, cls.recovered, cls.new_generation):
            if not isinstance(result, MappingResult) or result.pose is None or result.inliers < 25:
                raise AssertionError("production RGB-D PnP fixture did not track")

        def no_wheel_extrapolation(*args, **kwargs):
            raise AssertionError("same-exposure fixture must not extrapolate a pose")

        current = CurrentView(MOUNT, None, no_wheel_extrapolation, clock=lambda: 20.5)
        cls.current = current.observe(cls.packet, cls.good, ())

    @classmethod
    def tearDownClass(cls):
        cv2.setNumThreads(cls.previous_threads)

    def frames(self):
        return LocalOdometryFrames("live-session", clock=lambda: 30.)

    def test_real_pose_declares_only_its_original_local_epoch(self):
        snapshot = self.frames().snapshot(self.good)
        self.assertIsInstance(snapshot, LocalOdometrySnapshot)
        self.assertNotIsInstance(snapshot, MapSnapshot)
        self.assertEqual(snapshot.epoch, (self.good.camera_generation, self.good.epoch))
        self.assertEqual(snapshot.source_cap, self.good.cap)
        self.assertEqual(snapshot.source_stamp, self.good.depth_exposure_s)
        self.assertEqual(snapshot.published_at, self.good.published_at)
        self.assertEqual(snapshot.revision, 1)
        np.testing.assert_array_equal(snapshot.T_map_from_odom, np.eye(4))
        self.assertEqual(snapshot.static_points_map.shape, (0, 3))
        self.assertEqual((snapshot.keyframes, snapshot.visual_edges), (0, 0))
        self.assertEqual(snapshot.confidence, "odometry_only")
        self.assertEqual(snapshot.provenance, "local_rgbd_odometry")
        self.assertFalse(snapshot.continuity_verified)
        self.assertIsNone(snapshot.reference_scope)
        self.assertEqual((snapshot.reference_caps, snapshot.query_caps), ((), ()))

    def test_immutable_arrays_and_fields_survive_pickle(self):
        original = self.frames().snapshot(self.good)
        for snapshot in (original, pickle.loads(pickle.dumps(original))):
            with self.assertRaises(FrozenInstanceError):
                snapshot.revision = 2
            for array in (snapshot.T_map_from_odom, snapshot.static_points_map):
                self.assertFalse(array.flags.writeable)
                with self.assertRaises(ValueError):
                    array.setflags(write=True)
            with self.assertRaises(ValueError):
                snapshot.T_map_from_odom[0, 3] = 10.

    def test_snapshot_reads_never_refresh_original_source_or_revision(self):
        now = [30.]
        frames = LocalOdometryFrames("live-session", clock=lambda: now[0])
        first = frames.snapshot(self.good)
        now[0] = 50.
        self.assertIs(frames.snapshot(self.good), first)
        current = frames.snapshot(self.current)
        self.assertEqual(current.scope, first.scope)
        self.assertEqual(current.revision, first.revision)
        self.assertEqual(current.source_stamp, self.current.depth_exposure_s)
        self.assertEqual(current.published_at, 20.5)
        self.assertNotEqual(current.published_at, now[0])

    def test_epoch_and_generation_changes_retire_old_worlds_without_links(self):
        frames = self.frames()
        first = frames.snapshot(self.good)
        self.assertIsNone(frames.snapshot(self.lost))
        self.assertIsNone(frames.snapshot(self.good))
        recovered = frames.snapshot(self.recovered)
        self.assertNotEqual(first.frame_id, recovered.frame_id)
        self.assertNotEqual(first.submap_id, recovered.submap_id)
        self.assertNotEqual(first.world_scope, recovered.world_scope)
        self.assertFalse(recovered.continuity_verified)
        self.assertIsNone(recovered.reference_scope)
        self.assertIsNone(frames.snapshot(self.new_generation_initial))
        self.assertIsNone(frames.snapshot(self.recovered))
        changed = frames.snapshot(self.new_generation)
        self.assertNotEqual(changed.world_scope, recovered.world_scope)
        self.assertEqual(changed.revision, 1)
        self.assertFalse(changed.matches(first.generation, first.epoch))
        self.assertFalse(changed.matches(recovered.generation, recovered.epoch))

    def test_occupied_hint_and_goal_consumers_accept_the_explicit_duck_contract(self):
        snapshot = self.frames().snapshot(self.good)
        scope = dict(generation=snapshot.generation, epoch=snapshot.epoch)
        self.assertEqual(occupied_hints_odom(snapshot, **scope).shape, (0, 2))
        self.assertEqual(map_xy_to_odom(snapshot, (2., -3.), **scope), (2., -3.))
        self.assertTrue(snapshot.matches(**scope, session_id="live-session",
            submap_id=snapshot.submap_id, frame_id=snapshot.frame_id))
        for change in (dict(session_id="other"), dict(submap_id="other"), dict(frame_id="other")):
            self.assertFalse(snapshot.matches(**scope, **change))
        self.assertFalse(snapshot.matches(snapshot.generation, None))
        with self.assertRaises(ValueError):
            occupied_hints_odom(snapshot, generation=snapshot.generation,
                                epoch=(snapshot.generation, snapshot.epoch[1] + 1))

    def test_missing_future_nonfinite_or_unproven_results_never_supply_a_pose(self):
        invalid = [None, SimpleNamespace(**vars(self.good)), self.initial,
            replace(self.good, pose=None), replace(self.good, pose=(0., math.nan, 0.)),
            replace(self.good, pose=(0., 0.)), replace(self.good, published_at=31.),
            replace(self.good, published_at=math.inf), replace(self.good, published_at=1.),
            replace(self.good, color_exposure_s=31., depth_exposure_s=31.0001, published_at=31.1),
            replace(self.good, camera_generation=-1), replace(self.good, epoch=-1),
            replace(self.good, epoch=True), replace(self.good, cap=-1),
            replace(self.good, source="unverified_external_pose"),
            replace(self.good, quality="lost")]
        for observation in invalid:
            with self.subTest(observation=repr(observation)[:120]):
                self.assertIsNone(self.frames().snapshot(observation))

    def test_session_ids_are_stable_per_owner_and_never_share_worlds(self):
        first, second = LocalOdometryFrames(clock=lambda: 30.), LocalOdometryFrames(clock=lambda: 30.)
        a, b = first.snapshot(self.good), second.snapshot(self.good)
        self.assertTrue(a.session_id)
        self.assertEqual(first.session_id, a.session_id)
        self.assertNotEqual(a.session_id, b.session_id)
        self.assertNotEqual(a.world_scope, b.world_scope)
        for session in ("", 1, "x" * 257):
            with self.subTest(session=session):
                with self.assertRaises(ValueError):
                    LocalOdometryFrames(session)

    def test_cache_does_not_retain_observation_or_image_history(self):
        frames = self.frames()
        observation = replace(self.good)
        reference = weakref.ref(observation)
        snapshot = frames.snapshot(observation)
        del observation
        gc.collect()
        self.assertIsNone(reference())
        self.assertIs(frames.snapshot(self.good), snapshot)


if __name__ == "__main__":
    unittest.main()
