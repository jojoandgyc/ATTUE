"""The current-view raster can keep arriving while global history is backed up."""
from dataclasses import replace
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from attue import live_mapping as lm
from attue.live_frontend import LiveFrontend
from attue.unified_continuation import _occupied
from attue.unified_local import _retained_occupancy
from attue.unified_session import UnifiedNavigation
from test_live_mapping import H, MOUNT, W, frame
from test_raw_visual_fanout import RawHub, wait_until


def test_real_ranges_outside_the_raster_reach_both_inputs_but_empty_depth_does_not(tmp_path):
    nav = UnifiedNavigation(Mock(), MOUNT, Mock(), tmp_path, wheel_model=Mock(),
                            scene_archive=False)
    epoch = (1, 1)
    nav.world = Mock(epoch=epoch)
    nav.world.pose_at.return_value = (0., 0., 0.)
    nav.routes = Mock()
    cells = np.full(lm.pc.GRID_SHAPE, -1, np.int8)
    layers = (cells, cells.copy(), np.zeros(cells.shape, bool), None)
    raw = np.zeros((4, 4), np.uint16)
    pkt = SimpleNamespace(prepared_layers=layers, depth_mm=raw, cap=1, camera_generation=1,
                          depth_exposure_s=10.)
    nav._deliver_near_depth(pkt)
    nav._deliver_depth(pkt)
    nav.routes.submit_near_map.assert_not_called()
    nav.routes.submit_map.assert_not_called()

    raw.fill(9000)
    pkt.hub_ready_s, pkt.grid_started_s, pkt.grid_finished_s = 10.11, 10.14, 10.19
    pkt.grid_timings = (("projection", 4.7, 50.),)
    nav._deliver_near_depth(pkt)
    nav._deliver_depth(pkt)
    near = nav.routes.submit_near_map.call_args.args[0]
    assert (near.hub_ready_at, near.grid_started_at, near.grid_finished_at,
            near.projection_cpu_ms) == (10.11, 10.14, 10.19, 4.7)
    for submit in (nav.routes.submit_near_map, nav.routes.submit_map):
        raster, = submit.call_args.args
        assert raster.has_depth_returns and raster.stamp == pkt.depth_exposure_s
        assert submit.call_args.kwargs == {"epoch": epoch}
        assert np.all(raster.cells == -1)


def test_near_and_full_deliveries_share_only_immutable_occupied_evidence(tmp_path):
    hub = RawHub()
    nav = UnifiedNavigation(hub, MOUNT, Mock(), tmp_path, wheel_model=Mock(),
                            start_clear_m=.5, scene_archive=False)
    nav.world = Mock(epoch=(1, 1))
    nav.world.pose_at.return_value = (0., 0., 0.)
    nav.routes = Mock()
    grid = np.full(lm.pc.GRID_SHAPE, -1, np.int8)
    static = grid.copy()
    dynamic = np.zeros(grid.shape, bool)
    grid[80, 20] = grid[80, 21] = 1
    static[81, 22] = 1
    dynamic[82, 23] = True
    layers = grid, static, dynamic, np.empty((0, 3))
    for layer in layers:
        layer.setflags(write=False)
    edge = lm.PersonEdgeEvidence(np.array([[.6, .025, .8]]), np.array([[80, 21]]))
    image = np.zeros((H, W), np.uint8)
    hub.offer(frame(1, image, np.full(image.shape, 2000, np.uint16)))
    with patch("attue.live_frontend.prepare_current_with_edges", return_value=(layers, edge)):
        nav.frontend._ingest()
        nav.frontend._grid()
        nav.frontend._deliver_prepared()

    near, = nav.routes.submit_near_map.call_args.args
    full, = nav.routes.submit_map.call_args.args
    assert np.any(full.cells == 0) and np.all(full.observed_cells[full.cells == 0] < 0)
    assert not full.cells.flags.writeable and not full.static.flags.writeable
    mask = _occupied(near)
    assert _occupied(full) is mask and not mask.flags.writeable
    assert list(zip(*np.nonzero(mask))) == [(80, 20), (80, 21), (81, 22), (82, 23)]
    near.prepare_contact_bounds()
    full.prepare_contact_bounds()
    assert near.occupied_bounds is full.occupied_bounds
    assert full.occupied_bounds == (20, 80, 24, 83)

    filtered = _retained_occupancy(full, full.stamp+1., full.stamp+1.5)
    assert list(zip(*np.nonzero(filtered))) == [(80, 20), (81, 22)]
    assert mask[80, 21] and mask[82, 23]

    replay = replace(full, cells=np.zeros_like(grid), static=None, dynamic=None)
    assert replay.occupied_raster is None and not _occupied(replay).any()
    replay.cells[0, 0] = 1
    assert _occupied(replay)[0, 0]


def test_near_view_keeps_refreshing_while_full_map_waits():
    hub = RawHub()
    capacity_waited = threading.Event()
    free_capacity = threading.Event()
    delivery_waited = threading.Event()
    finish_delivery = threading.Event()
    near, full = [], []

    def wait_for_capacity():
        capacity_waited.set()
        return free_capacity.wait(3.)

    def deliver_full(packet):
        full.append(packet)
        if packet.cap == 3:
            delivery_waited.set()
            assert finish_delivery.wait(3.)

    frontend = LiveFrontend(
        hub, MOUNT, Mock(), raw_fanout=True, prepare_write_snapshot=False,
        on_near_grid=near.append, on_prepared_grid=deliver_full,
        wait_for_grid_slot=wait_for_capacity,
    )
    image = np.zeros((H, W), dtype=np.uint8)
    depth = np.full((H, W), 2000, dtype=np.uint16)
    cell_grid = np.zeros(lm.pc.GRID_SHAPE, np.int8)
    layers = (cell_grid, cell_grid, np.zeros_like(cell_grid, bool), np.empty((0, 3)))

    def offer(cap):
        packet = frame(cap, image, depth)
        hub.offer(packet)
        wait_until(lambda: near and near[-1].cap == cap)
        assert near[-1].depth_exposure_s == packet.depth_exposure_s

    with (patch("attue.live_frontend.prepare_current", return_value=layers) as prepare,
          patch("attue.live_frontend.has_source_depth", wraps=lm.has_source_depth) as read_validity):
        frontend.start()
        try:
            offer(1)
            assert capacity_waited.wait(2.)
            offer(2)
            offer(3)
            wait_until(lambda: frontend._pending_prepared is near[-1])
            assert not full
            free_capacity.set()
            assert delivery_waited.wait(2.)
            assert full[0] is near[2]

            offer(4)
            offer(5)
            wait_until(lambda: frontend._pending_prepared is near[-1])
            assert [packet.cap for packet in full] == [3]
            finish_delivery.set()
            wait_until(lambda: len(full) == 2)
            assert full[1] is near[4]
            assert [call.args[0].cap for call in prepare.call_args_list] == [1, 2, 3, 4, 5]
            assert all(packet.source_depth_valid is True for packet in near)
            assert read_validity.call_count == len(near)
            assert all(packet.occupied_raster is None for packet in near)
        finally:
            free_capacity.set()
            finish_delivery.set()
            frontend.close()
    assert not hub.errors


def test_generation_switch_clears_pending_full_raster():
    hub = RawHub()
    waited, free = threading.Event(), threading.Event()
    near, full = [], []

    def wait_for_capacity():
        waited.set()
        return free.wait(3.)

    frontend = LiveFrontend(
        hub, MOUNT, Mock(), raw_fanout=True, prepare_write_snapshot=False,
        on_near_grid=near.append, on_prepared_grid=full.append,
        wait_for_grid_slot=wait_for_capacity,
    )
    image = np.zeros((H, W), dtype=np.uint8)
    depth = np.full((H, W), 2000, dtype=np.uint16)
    cell_grid = np.zeros(lm.pc.GRID_SHAPE, np.int8)
    layers = (cell_grid, cell_grid, np.zeros_like(cell_grid, bool), np.empty((0, 3)))
    with patch("attue.live_frontend.prepare_current", return_value=layers):
        frontend.start()
        try:
            hub.offer(frame(1, image, depth, gen=1))
            assert waited.wait(2.)
            hub.offer(frame(1, image, depth, gen=2))
            wait_until(lambda: near and near[-1].camera_generation == 2)
            wait_until(lambda: frontend._pending_prepared is near[-1])
            free.set()
            wait_until(lambda: bool(full))
            assert len(full) == 1
            assert full[0] is near[-1]
        finally:
            free.set()
            frontend.close()
    assert not hub.errors
