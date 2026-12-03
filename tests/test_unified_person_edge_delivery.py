"""Replay the normal depth delivery and both consumers of an ambiguous contact."""
from unittest.mock import Mock

import numpy as np

from attue.unified_continuation import NearContact, PERSON_CONTACT_S
from attue.unified_local import _retained_occupancy
from attue.unified_routes import _MapHistory
from attue.unified_session import UnifiedNavigation
from test_live_mapping import H, W, MOUNT, frame


def test_current_hit_and_same_height_clearance_reach_the_formal_map(tmp_path):
    epoch = (1, 1)
    nav = UnifiedNavigation(Mock(), MOUNT, Mock(), tmp_path, wheel_model=Mock(), scene_archive=False)
    nav.world = Mock(epoch=epoch)
    nav.world.pose_at.return_value = (0., 0., 0.)
    nav.routes = Mock()
    history = _MapHistory(.05)

    def observe(cap, depth, boxes):
        packet = frame(cap, np.zeros((H, W), np.uint8), depth, boxes=boxes)
        nav.frontend._raw_generation = 1
        nav.frontend._pending_grid = packet
        nav.frontend._grid()
        near = nav.routes.submit_near_map.call_args.args[0]
        nav._deliver_depth(nav.frontend._pending_prepared)
        full = nav.routes.submit_map.call_args.args[0]
        assert near.cap == full.cap == cap
        return near, full, history.update(full, epoch, cap)

    depth = np.full((H, W), 3000, np.uint16)
    depth[120:346, 264:395] = 1600
    depth[236:246, 260:265] = 2000
    near, full, occupied = observe(1, depth, ((.4, .18, .68, .90),))
    assert near.person_edges is full.person_edges
    assert near.edge_depth is None and full.edge_depth[0] is depth
    r, c = full.person_edges.cells[0]
    contact = NearContact.measured(near, r, c, ordinary_until=near.stamp+1.5)
    assert near.cells[r, c] == 1 and full.static[r, c] == -1
    assert contact.expires_at == near.stamp + PERSON_CONTACT_S
    assert not _retained_occupancy(full, full.stamp+.9, full.stamp+1.5)[r, c]
    x, y, _ = full.person_edges.points[0]
    def world_cell(geometry):
        col, row = np.floor((np.array([x,y])-geometry.origin)/geometry.resolution).astype(int)
        return geometry.cells[row, col]
    assert world_cell(occupied) == 1

    # No new person detection is required to use an exposure as a depth witness.
    _, _, empty = observe(2, np.full_like(depth, 3000), None)
    assert world_cell(empty) != 1
    assert history.person_edges.cleared_count > 0
