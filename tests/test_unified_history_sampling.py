from dataclasses import replace
import threading
from unittest.mock import Mock, patch

import numpy as np

from attue import live_mapping as lm
from attue.live_frontend import LiveFrontend
from attue.unified_routes import HISTORY_FUSION_INTERVAL_S, UnifiedRoutePlanner, _MapHistory
from test_live_mapping import H, MOUNT, W, frame as camera_frame
from test_raw_visual_fanout import RawHub, wait_until
from test_unified_routes import SCOPE, frame


def test_history_sampling_uses_latest_prepared_frame_without_throttling_near_stream():
    clock = [10.]
    hub = RawHub()
    planner = UnifiedRoutePlanner(clock=lambda: clock[0])
    near, full = [], []

    def on_full(packet):
        full.append(packet.cap)
        source = replace(frame(), cap=packet.cap, stamp=packet.depth_exposure_s)
        assert planner.submit_map(source, epoch=SCOPE)

    frontend = LiveFrontend(
        hub, MOUNT, Mock(), raw_fanout=True, prepare_write_snapshot=False,
        on_near_grid=lambda packet: near.append(packet.cap), on_prepared_grid=on_full,
        wait_for_grid_slot=planner.wait_for_map_slot,
    )
    image = np.zeros((H, W), dtype=np.uint8)
    depth = np.full((H, W), 2000, dtype=np.uint16)
    cell_grid = np.zeros(lm.pc.GRID_SHAPE, np.int8)
    layers = cell_grid, cell_grid, np.zeros_like(cell_grid, bool), np.empty((0, 3))

    def offer(cap, stamp):
        packet = replace(camera_frame(cap, image, depth), color_exposure_s=stamp-.0001,
                         depth_exposure_s=stamp)
        hub.offer(packet)
        wait_until(lambda: near and near[-1] == cap)

    with patch("attue.live_frontend.prepare_current", return_value=layers):
        planner.start()
        frontend.start()
        try:
            offer(1, 9.99)
            wait_until(lambda: planner._geometry is not None)
            clock[0] = 10.05
            offer(2, 10.04)
            clock[0] = 10.10
            offer(3, 10.09)
            wait_until(lambda: (frontend._pending_prepared is not None and
                                frontend._pending_prepared.cap == 3))
            assert full == [1]
            clock[0] = 10. + HISTORY_FUSION_INTERVAL_S + .01
            with planner._cv:
                planner._cv.notify_all()
            wait_until(lambda: full == [1, 3])
            assert near == [1, 2, 3]
            wait_until(lambda: planner._geometry.stamp == 10.09)
        finally:
            planner.close()
            frontend.close()
    assert not hub.errors


def test_expired_candidate_does_not_replace_history_or_clear_measured_wall():
    clock = [10.]
    discarded = threading.Event()
    actual = _MapHistory.update

    def trace(event, *, phase, **details):
        if event == "attue_route_map" and phase == "discarded":
            assert details["reason"] == "map_expired_during_build"
            discarded.set()

    def delayed(history, source, epoch, revision):
        result = actual(history, source, epoch, revision)
        if source.cap == 101:
            # A free frame finished after its deadline. It cannot erase the
            # previously accepted wall even if rasterization already mutated it.
            clock[0] = 11.7
        return result

    planner = UnifiedRoutePlanner(clock=lambda: clock[0], trace=trace)
    with patch("attue.unified_routes._MapHistory.update", delayed):
        planner.start()
        try:
            assert planner.submit_map(frame(wall=True), epoch=SCOPE)
            wait_until(lambda: planner._geometry is not None)
            clock[0] = 10.1
            assert planner.submit_map(frame(at=10.1), epoch=SCOPE)
            assert discarded.wait(2.)
            assert planner._geometry.stamp == 10.
            assert not planner.submit_map(frame(at=10.15), epoch=SCOPE)

            holes = frame(at=11.69, fill=-1)
            assert not planner.submit_map(holes, epoch=SCOPE)
            assert planner._geometry.stamp == 10.
            far_returns = replace(frame(at=11.7, fill=-1), source_depth_valid=True)
            assert planner.submit_map(far_returns, epoch=SCOPE)
            wait_until(lambda: planner._geometry.stamp == 11.7)
            assert planner._geometry.revision == 2
            assert (planner._geometry.cells == 1).any()
        finally:
            planner.close()


def test_raster_which_expires_in_mailbox_never_reaches_builder():
    clock = [10.]
    dropped = threading.Event()

    def trace(event, *, phase, **details):
        if event == "attue_route_map" and phase == "discarded":
            assert details["reason"] == "map_expired_before_build"
            dropped.set()

    planner = UnifiedRoutePlanner(clock=lambda: clock[0], trace=trace)
    with patch("attue.unified_routes._MapHistory.update") as build:
        try:
            assert planner.submit_map(frame(), epoch=SCOPE)
            clock[0] = 12.
            planner.start()
            assert dropped.wait(2.)
            build.assert_not_called()
            assert planner._geometry is None
        finally:
            planner.close()


def test_epoch_change_discards_inflight_history_without_blocking_new_near_input():
    entered, release, discarded = threading.Event(), threading.Event(), threading.Event()
    actual = _MapHistory.update
    new_epoch = SCOPE[0]+1, SCOPE[1]

    def delayed(history, source, epoch, revision):
        if epoch == SCOPE:
            entered.set()
            assert release.wait(2.)
        return actual(history, source, epoch, revision)

    def trace(event, *, phase, **details):
        if event == "attue_route_map" and phase == "discarded":
            assert details["reason"] == "map_epoch_replaced"
            discarded.set()

    planner = UnifiedRoutePlanner(trace=trace, clock=lambda: 10.2)
    with patch("attue.unified_routes._MapHistory.update", delayed):
        planner.start()
        try:
            assert planner.submit_map(frame(wall=True), epoch=SCOPE)
            assert entered.wait(2.)
            fresh = replace(frame(at=10.2, fill=-1), source_depth_valid=True)
            planner.submit_near_map(fresh, epoch=new_epoch)
            assert planner._near_map is fresh
            assert planner.submit_map(fresh, epoch=new_epoch)
            release.set()
            assert discarded.wait(2.)
            wait_until(lambda: planner._geometry is not None)
            assert planner._geometry.stamp == fresh.stamp
            assert planner._geometry.revision == 1
            assert not (planner._geometry.cells == 1).any()
        finally:
            release.set()
            planner.close()
