"""A delayed CPU producer cannot block motor reads or publish revoked work."""
from dataclasses import replace
import threading
import time
from types import SimpleNamespace
import unittest

from attue.continuation_worker import (ContinuationJob, ContinuationWorker,
                                       continuation_key)


class ContinuationWorkerTest(unittest.TestCase):
    def job(self, key, revision=1):
        return ContinuationJob(key, revision, object(), object(), None,
                               [(10., 0., 0., True)], object(), object())

    def result(self, worker, key):
        deadline = time.monotonic() + 2.
        while time.monotonic() < deadline:
            result = worker.latest()
            if result is not None and result.key == key:
                return result
            time.sleep(.001)
        self.fail("continuation result was not published")

    def test_latest_pending_coalesces_while_completed_current_authority_remains_usable(self):
        first_started, release_first = threading.Event(), threading.Event()
        last_started, release_last = threading.Event(), threading.Event()
        calls = []
        jobs = [self.job(name) for name in ("first", "superseded", "last")]
        names = {id(job.oldroute): job.key for job in jobs}
        def compute(oldroute, *args, **kwargs):
            name = names[id(oldroute)]
            calls.append(name)
            if name == "first":
                first_started.set()
                release_first.wait(2.)
            if name == "last":
                last_started.set()
                release_last.wait(2.)
            return name
        worker = ContinuationWorker(work=compute).start()
        try:
            self.assertTrue(worker.submit(jobs[0]))
            self.assertTrue(first_started.wait(2.))
            self.assertIsNone(worker.latest())
            self.assertTrue(worker.submit(jobs[1]))
            self.assertTrue(worker.submit(jobs[2]))
            self.assertFalse(worker.submit(jobs[2]))
            release_first.set()
            self.assertTrue(last_started.wait(2.))
            # A stream of new observations must not starve all completed work.
            self.assertEqual(worker.latest().key, "first")
            release_last.set()
            self.assertEqual(self.result(worker, "last").route, "last")
            self.assertEqual(calls, ["first", "last"])
        finally:
            release_first.set()
            release_last.set()
            self.assertTrue(worker.close())

    def test_revocation_suppresses_inflight_result_for_same_or_new_revision(self):
        for revision in (1, 2):
            with self.subTest(revision=revision):
                first_started, release_first = threading.Event(), threading.Event()
                new_started, release_new = threading.Event(), threading.Event()
                old, new = self.job("old"), self.job("new", revision)
                def compute(route, *args, **kwargs):
                    if route is old.oldroute:
                        first_started.set()
                        release_first.wait(2.)
                        return "revoked"
                    new_started.set()
                    release_new.wait(2.)
                    return "authorized"
                worker = ContinuationWorker(work=compute).start()
                try:
                    worker.submit(old)
                    self.assertTrue(first_started.wait(2.))
                    self.assertTrue(worker.invalidate(revision))
                    worker.submit(new)
                    release_first.set()
                    self.assertTrue(new_started.wait(2.))
                    self.assertIsNone(worker.latest())
                    release_new.set()
                    self.assertEqual(self.result(worker, "new").route, "authorized")
                    self.assertFalse(worker.invalidate(0))
                    self.assertEqual(worker.latest().key, "new")
                    self.assertFalse(worker.submit(self.job("too old", 0)))
                finally:
                    release_first.set()
                    release_new.set()
                    self.assertTrue(worker.close())

    def test_errors_are_attached_to_the_exact_job_and_new_authority_clears_them(self):
        first = self.job("fault")
        error = ValueError("invalid immutable geometry")
        def compute(route, *args, **kwargs):
            if route is first.oldroute:
                raise error
            return "valid"
        worker = ContinuationWorker(work=compute).start()
        try:
            worker.submit(first)
            observed = self.result(worker, "fault")
            self.assertIs(observed.error, error)
            self.assertIsNone(observed.route)
            worker.submit(self.job("good", 2))
            observed = self.result(worker, "good")
            self.assertEqual(observed.revision, 2)
            self.assertIsNone(observed.error)
            self.assertEqual(observed.route, "valid")
        finally:
            self.assertTrue(worker.close())

    def test_close_is_bounded_and_late_cpu_work_cannot_republish(self):
        started, release = threading.Event(), threading.Event()
        def compute(*args, **kwargs):
            started.set()
            release.wait(2.)
            return "too late"
        worker = ContinuationWorker(work=compute).start()
        try:
            worker.submit(self.job("pending"))
            self.assertTrue(started.wait(2.))
            self.assertFalse(worker.close(.001))
            self.assertIsNone(worker.latest())
            self.assertFalse(worker.submit(self.job("after close", 2)))
            with self.assertRaisesRegex(RuntimeError, "closed"):
                worker.start()
        finally:
            release.set()
            self.assertTrue(worker.close())
        self.assertIsNone(worker.latest())

    def test_source_clock_and_wheel_snapshot_are_not_renewed_by_the_worker(self):
        import test_route_handoff2124 as route_fixture
        route_fixture.RemainingRouteTest.setUpClass()
        fixture = route_fixture.RemainingRouteTest()
        fixture.setUp()
        job = ContinuationJob("measured", 1, fixture.route, fixture.packet, fixture.person,
                              fixture.wheels, fixture.model, fixture.motion_since)
        original = job.wheels
        fixture.wheels.append((99., 500., -500., False))
        self.assertEqual(job.wheels, original)
        worker = ContinuationWorker(clock=lambda: 10.3).start()
        try:
            worker.submit(job)
            result = self.result(worker, "measured")
            self.assertAlmostEqual(result.route.plan.map_stamp, 10.2)
            self.assertAlmostEqual(result.route.plan.target_stamp, 10.15)
            self.assertAlmostEqual(result.route.plan.valid_until, 10.45)
        finally:
            self.assertTrue(worker.close())
        late = ContinuationWorker(clock=lambda: 10.6).start()
        try:
            late.submit(replace(job, key="late"))
            self.assertIsNone(self.result(late, "late").route)
        finally:
            self.assertTrue(late.close())

    def test_future_feedback_does_not_trigger_repeated_exposure_work(self):
        route = SimpleNamespace(plan=SimpleNamespace(target_stamp=10.))
        packet = SimpleNamespace(camera_generation=1, cap=6, depth_exposure_s=10.2)
        person = SimpleNamespace(cap=5, exposure_s=10.15, published_s=10.25,
                                 identity=(1, 1, 1), xy=(3., 0.))
        wheels = [(10.0, 0., 0., True), (10.2, 1., 2., True)]
        key = continuation_key(4, route, packet, person, wheels)
        self.assertEqual(key, continuation_key(4, route, packet, person,
                         wheels + [(10.25, 20., -20., True), (10.3, 0., 0., True)]))
        self.assertNotEqual(key, continuation_key(4, route, packet, person,
                            wheels[:-1] + [(10.2, 3., 4., True)]))
        self.assertNotEqual(key, continuation_key(5, route, packet, person, wheels))

    def test_first_wheel_sample_closing_an_exposure_bracket_resubmits_once(self):
        route = SimpleNamespace(plan=SimpleNamespace(target_stamp=10.))
        packet = SimpleNamespace(camera_generation=1, cap=6, depth_exposure_s=10.2)
        wheels = [(10.0, 0., 0., True), (10.1, 1., 2., True)]
        open_end = continuation_key(4, route, packet, None, wheels)
        wheels.append((10.22, 2., 2., True))
        closed_end = continuation_key(4, route, packet, None, wheels)
        self.assertNotEqual(open_end, closed_end)
        wheels.append((10.25, 10., -10., True))
        self.assertEqual(closed_end, continuation_key(4, route, packet, None, wheels))


if __name__ == "__main__":
    unittest.main()
