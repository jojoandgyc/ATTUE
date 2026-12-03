import tempfile
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
import unittest

import numpy as np

from attue.shadow_stream import Frame, LatestOnlyStream, build_map, load_frames


def until(predicate):
    deadline = monotonic()+2.
    while not predicate():
        if monotonic() >= deadline:
            raise AssertionError("worker did not reach expected state")
        sleep(.001)


class ShadowStreamTests(unittest.TestCase):
    def test_only_latest_pending_and_read_while_builder_blocked(self):
        started, release, finished_old = Event(), Event(), Event()
        jobs = []
        def build(frame):
            jobs.append(frame.cap)
            if frame.cap == 2:
                started.set()
                if not release.wait(2.):
                    raise TimeoutError()
            return frame.payload
        base = monotonic()
        with LatestOnlyStream(build) as stream:
            stream.submit(Frame(1, 1, base, "old"))
            until(lambda: stream.state.emitted == 1)
            stream.submit(Frame(1, 2, base+.01, "in flight"))
            try:
                self.assertTrue(started.wait(1.))
                stream.submit(Frame(1, 3, base+.02, "will drop"))
                stream.submit(Frame(1, 4, base+.03, "latest"))
                observed = []
                def consumer():
                    observed.append(stream.read(1, .5, base+.03))
                    finished_old.set()
                reader = Thread(target=consumer)
                reader.start()
                self.assertTrue(finished_old.wait(.5))
                reader.join()
                self.assertEqual(observed[0].state.enqueued_cap, 4)
                self.assertEqual((observed[0].status, observed[0].snapshot.value), ("ready", "old"))
                self.assertIsNone(stream.read(1, .02, base+.03).snapshot)
            finally:
                release.set()
            until(lambda: stream.state.emitted == 3)
            self.assertEqual((jobs, stream.state.overwritten), ([1, 2, 4], 1))
            self.assertEqual(stream.state.published.value, "latest")

    def test_generation_change_drops_inflight_result_and_prior_publication(self):
        release, started = Event(), Event()
        def build(f):
            if f.cap == 9:
                started.set()
                release.wait(2.)
            return f.payload
        t = monotonic()
        with LatestOnlyStream(build) as stream:
            stream.submit(Frame(1, 8, t, "old good"))
            until(lambda: stream.state.emitted == 1)
            stream.submit(Frame(1, 9, t+.01, "must discard"))
            try:
                self.assertTrue(started.wait(1.))
                stream.advance_generation(2)
                self.assertEqual(stream.read(1, 1.).status, "generation_mismatch")
                self.assertEqual(stream.read(2, 1.).status, "pending")
                self.assertIsNone(stream.state.enqueued_cap)
                stream.submit(Frame(2, 1, t+.02, "new"))
                with self.assertRaises(ValueError):
                    stream.submit(Frame(1, 10, t+.03, "too late"))
            finally:
                release.set()
            until(lambda: stream.state.emitted == 2)
            self.assertEqual((stream.state.published.value, stream.state.discarded_in_flight), ("new", 1))
            with self.assertRaises(ValueError):
                stream.submit(Frame(2, 1, t+.04, "duplicate"))

    def test_backend_error_recovery_future_and_expired_source(self):
        def build(f):
            if f.payload == "bad":
                raise ValueError("injected")
            return "good"
        t = monotonic()
        with LatestOnlyStream(build) as stream:
            self.assertEqual(stream.read(1, 1.).status, "empty")
            stream.submit(Frame(3, 1, t, "bad"))
            until(lambda: stream.state.failed == 1)
            self.assertEqual(stream.read(3, 1.).status, "backend_error")
            self.assertIn("CAP1", stream.state.error)
            stream.submit(Frame(3, 2, t+.01, "ok"))
            until(lambda: stream.state.emitted == 1)
            self.assertIsNone(stream.state.error)
            self.assertEqual(stream.read(3, .05, t).status, "expired")
            self.assertEqual(stream.read(3, .05, t+.1).status, "expired")
            self.assertEqual(stream.read(3, .05, t+.03).snapshot.value, "good")
        self.assertEqual(stream.read(3, 1.).status, "closed")

    def test_close_timeout_is_observable_and_late_result_cannot_publish(self):
        release, started = Event(), Event()
        def build(f):
            started.set()
            release.wait(2.)
            return "old"
        stream = LatestOnlyStream(build)
        stream.submit(Frame(1, 1, monotonic(), None))
        try:
            self.assertTrue(started.wait(1.))
            with self.assertRaises(TimeoutError):
                stream.close(.01)
            self.assertEqual(stream.read(1, 1.).status, "closed")
            with self.assertRaises(RuntimeError):
                stream.submit(Frame(2, 1, monotonic(), None))
        finally:
            release.set()
            stream.close()
        self.assertEqual((stream.state.emitted, stream.state.discarded_in_flight), (0, 1))

    def test_archive_replay_pacing_and_immutable_snapshot_cells(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"snapshots.npz"
            np.savez(path, grid=np.array([[[-1, 0], [1, 0]]]*2, dtype=np.int8),
                     capture_id=[10, 13], camera_generation=[2, 2], sampled_at=[9., 9.4],
                     target_xy=[[np.nan, np.nan]]*2, resolution=.1, x_min=0., y_min=-1.)
            first, second = load_frames(path, 2, 4.)
        self.assertEqual(first.stamp_s, 0.)
        self.assertAlmostEqual(second.stamp_s, .1)
        value = build_map(second, geometry=(.4,.2))
        self.assertEqual((value.known, value.occupied, value.route_status), (3, 1, "no_target"))
        self.assertIsInstance(value.grid.cells, bytes)


if __name__ == "__main__":
    unittest.main()
