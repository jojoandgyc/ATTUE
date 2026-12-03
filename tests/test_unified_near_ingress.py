"""The current-view raster can keep arriving while global history is backed up."""
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from attue import live_mapping as lm
from attue.live_frontend import LiveFrontend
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

    with patch("attue.live_frontend.prepare_current", return_value=layers) as prepare:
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
