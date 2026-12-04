"""Current-view checks run without a history raster or a connected device."""
from dataclasses import replace

import numpy as np
import pytest

from attue.planner import Pose, Segment
from attue.unified_continuation import RouteProgress, near_braking_contact
from attue.unified_execution import GlobalRoute
from attue.unified_local import check_current_leg, pending_route_contact, review_committed_view
from attue.unified_routes import RouteMap
from attue.spatial_frames import compose_planar, inverse_planar
from attue.swept_geometry import first_contact


START = Pose(0., 0., 0.)
NOW = 10.
FORWARD = Segment(.42, 0.)


def view(fill=-1, *, stamp=9.8, cap=100):
    cells = np.full((160, 150), fill, dtype=np.int8)
    return RouteMap(cells, (-.5, -4.), .05, (0.,0.,0.), stamp, cap)


def paint(frame, x_min, x_max, y_min, y_max, value):
    rows, cols = np.indices(frame.cells.shape)
    x = frame.origin[0] + (cols+.5)*frame.resolution
    y = frame.origin[1] + (rows+.5)*frame.resolution
    frame.cells[(x >= x_min) & (x <= x_max) & (y >= y_min) & (y <= y_max)] = value


@pytest.mark.parametrize("distance, turn", [(1.35, .07), (-.6, -.25), (0., 1.2), (.72, -1.1), (0., 3.5)])
def test_rotated_exposure_keeps_the_first_exact_contact(distance, turn):
    # Check individual obstacles (including along the chassis edges) against
    # the full polygon test before and after rotating the observation.
    world_start = (.55, -.23, .64)
    arc = Segment(distance, turn)
    start = Pose(*world_start)
    route = GlobalRoute("run", (1,0), 1, 1, start, (arc,), 11., clearance_m=.1)
    found, clear = 0, 0
    for exposure in ((.4, -.1, .53), (1.15, -.65, -1.1)):
        rel = compose_planar(inverse_planar(exposure), world_start)
        frame = replace(view(), pose=exposure)
        for row in range(45, 116, 7):
            for col in range(0, 66, 5):
                # Known static point on an otherwise unobserved frame.
                frame.cells[row, col] = 1
                expected = first_contact(lambda a,b,c,d: frame.cells[a:b,c:d] == 1,
                                         frame.cells.shape, frame.origin, frame.resolution, rel,
                                         distance, turn, 1., clearance=.1, inspect_visible_portion=True)
                actual = pending_route_contact(route, start, None, [(frame, 10.5)], NOW)
                if isinstance(expected, tuple):
                    assert actual is not None and (actual.row, actual.column) == expected[:2]
                    found += 1
                else:
                    assert actual is None
                    clear += 1
                frame.cells[row, col] = -1
    assert found and clear


def test_absent_current_depth_cannot_be_replaced_by_an_older_free_frame():
    frame = view()
    speed = RouteProgress(None, START, 0, 0., 9.98, 0., 0., 0., 60.)
    args = (speed, START, FORWARD, frame, None, NOW)
    assert check_current_leg(*args, clearance=.10)[1] == "near_space_unobserved"
    previous = view(fill=0, stamp=9.64, cap=99)
    assert check_current_leg(*args, clearance=.10, sources=(previous,))[1] == "near_space_unobserved"
    paint(frame, 3., 3.3, 2., 2.5, 0)
    assert check_current_leg(speed, START, FORWARD, replace(frame, stamp=9.24), None,
                             NOW, clearance=.10)[1] == "near_depth_expired"


def test_real_contact_in_motion_envelope_still_has_priority():
    frame = view()
    paint(frame, 3., 3.3, -.5, .5, 1)
    paint(frame, 1.32, 1.36, -.03, .03, 1)
    still = RouteProgress(None, START, 0, 0., 9.98, 0., 0., 0., 60.)
    leg, reason, contact = check_current_leg(still, START, FORWARD, frame, None, NOW, clearance=.10)
    assert leg is None and reason == "near_route_obstructed" and contact.frame is frame
    fast = replace(still, acknowledged_motion=(.40,0.,20.))
    leg, reason, contact = check_current_leg(fast, START, FORWARD, frame, None, NOW, clearance=.10)
    assert leg is None and reason == "near_braking_obstructed" and contact.frame is frame


def test_byte_encoded_dynamic_contact_in_fresh_view():
    frame = view(fill=0)
    dynamic = np.zeros_like(frame.cells, dtype=np.uint8)
    dynamic[80, 36] = 1  # 1.325 m forward, on the proposed first edge.
    frame = replace(frame, dynamic=dynamic)
    still = RouteProgress(None, START, 0, 0., 9.98, 0., 0., 0., 60.)
    leg, reason, hit = check_current_leg(still, START, FORWARD, frame, None, NOW, clearance=.10)
    assert leg is None and reason == 'near_route_obstructed' and hit.frame is frame


@pytest.mark.parametrize("mixed", [False, True])
def test_person_and_wall_are_independent_in_near_motion_and_publication_checks(mixed):
    frame = view(stamp=9.)
    frame.cells[80,36] = 1  # same contact on the short route and the measured braking sweep
    dynamic = frame.cells == 1
    static = frame.cells.copy() if mixed else np.full_like(frame.cells, -1)
    frame = replace(frame, dynamic=dynamic, static=static)
    route = GlobalRoute("run", (1,0), 1, 1, START, (FORWARD,), 11.)
    stopped = RouteProgress(route, START, 0, 0., 9.1, 0., 0., 0., 60.)
    moving = replace(stopped, acknowledged_motion=(.4,0.,20.))
    expected = 21. if mixed else 9.8
    assert near_braking_contact(moving, frame, 9.1, .1).expires_at == pytest.approx(expected)
    assert check_current_leg(stopped, START, FORWARD, frame, None, 9.1, clearance=.1)[2].expires_at == pytest.approx(expected)
    assert review_committed_view(route, START, None, frame, 9.1)[1].expires_at == pytest.approx(expected)

    # At age one second this frame is available to a commit as either a
    # near-only view (.8s) or a raw map view (1.5s). New holes prove nothing.
    newer = view(stamp=9.95)
    for ordinary_until in (9.8, 10.5):
        views = [(frame, ordinary_until), (newer, 10.75)]
        witness = pending_route_contact(route, START, None, views, NOW)
        if mixed:
            assert witness is not None and witness.expires_at == pytest.approx(expected)
        else:
            assert witness is None
        clear = replace(newer, cells=np.zeros_like(newer.cells))
        assert pending_route_contact(route, START, None, [(frame, ordinary_until), (clear, 10.75)], NOW) is None


@pytest.mark.parametrize("segment,expected", [
    (FORWARD, Segment(.30, 0.)), (Segment(-.15, 0.), Segment(-.15, 0.)),
    (Segment(0., .15), Segment(0., .15)), (Segment(0., -.15), Segment(0., -.15)),
])
def test_sweeping_unknown_space_uses_same_leg_as_measured_free_space(segment, expected):
    frame = view()
    paint(frame, 3., 3.3, 2., 2.5, 1)  # Side-only returns, off the vehicle's path.
    original = frame.cells.copy()
    position = Pose(.34, 0., 0.)
    still = RouteProgress(None, position, 0, 0., 9.98, 0., 0., 0., 60.)
    for source in (frame, view(fill=0)):
        checked, _, hit = check_current_leg(still, position, segment, source, None, NOW, clearance=.10)
        assert checked == expected and hit is None
    assert np.array_equal(frame.cells, original)


def test_expired_person_keeps_occluded_cell_unknown_without_resurrecting_a_cleared_wall():
    wall = view(stamp=9.)
    wall.cells[80,36] = 1
    wall = replace(wall, static=wall.cells.copy())
    unknown = np.full_like(wall.cells, -1)
    person = replace(wall, stamp=9.15, static=unknown, dynamic=(wall.cells==1))
    clear = view(fill=0, stamp=9.10)
    route = GlobalRoute("run", (1,0), 1, 1, START, (FORWARD,), 11.)
    views = [(wall, 9.8), (person, 9.95)]
    assert pending_route_contact(route, START, None, views, NOW).frame is wall
    assert pending_route_contact(route, START, None, [*views, (clear, 9.9)], NOW) is None


def test_contact_is_checked_at_current_axle_pose_in_the_exposure_frame():
    frame = replace(view(), pose=(1.0, 0., 0.))
    paint(frame, 3., 3.3, 2., 2.5, 0)
    position = Pose(1.45, 0., 0.)
    still = RouteProgress(None, position, 0, 0., 9.98, 0., 0., 0., 60.)
    args = (still, position, FORWARD, frame, None, NOW)
    assert check_current_leg(*args, clearance=.10)[0] == Segment(.30, 0.)
    paint(frame, 1.76, 1.79, -.04, .04, 1)
    leg, reason, hit = check_current_leg(*args, clearance=.10)
    assert leg is None and reason == "near_route_obstructed" and hit.frame is frame


def test_recent_positive_blocks_despite_new_unknown():
    frame = view()
    paint(frame, 3., 3.3, -.5, .5, 1)
    recent = view(stamp=9.6, cap=99)
    paint(recent, 1.28, 1.40, -.10, .10, 1)
    still = RouteProgress(None, START, 0, 0., 9.98, 0., 0., 0., 60.)
    result = check_current_leg(still, START, FORWARD, frame, None, NOW, clearance=.10,
                               sources=(recent,))
    assert result[0] is None and result[1] == "retained_route_obstructed"


def test_known_obstacle_outside_latest_grid_still_limits_the_vehicle():
    previous = view(stamp=9.6, cap=99)
    paint(previous, 1.28, 1.40, -.10, .10, 1)
    frame = replace(view(), origin=(2., -4.), source_depth_valid=True)
    still = RouteProgress(None, START, 0, 0., 9.98, 0., 0., 0., 60.)
    args = (still, START, FORWARD, frame, None, NOW)
    leg, reason, hit = check_current_leg(*args, clearance=.10, sources=(previous,))
    assert leg is None and reason == "retained_route_obstructed" and hit.frame is previous
    expired = replace(previous, stamp=9.2)
    assert check_current_leg(*args, clearance=.10, sources=(expired,))[0] == Segment(.30, 0.)


def test_review_of_committed_pivot_uses_current_view_without_marking_blind_cells_free():
    frame = view()
    pivot = Segment(0., -.4)
    route = GlobalRoute("run", (1, 1), 4, 1, START, (pivot,), 10.5, source_goal=object())
    progress = RouteProgress(route, START, 0, 0., 9.98, 0., -.1, 2., 60.)
    paint(frame, 2.6, 3.3, 1.2, 2., 0)
    cells = frame.cells.copy()
    assert review_committed_view(route, START, progress, frame, NOW) == ("clear", None)
    assert np.array_equal(cells, frame.cells)
    assert review_committed_view(route, START, replace(progress, feedback_at=9.75), frame, NOW)[0] == "unavailable"
    assert review_committed_view(route, START, replace(progress, yaw_rate=.2), frame, NOW)[0] == "unavailable"
    paint(frame, .95, 1.07, -.64, -.54, 1)
    state, contact = review_committed_view(route, START, progress, frame, NOW)
    assert state in ("blocked", "braking_blocked") and contact.frame is frame


def test_route_review_checks_distant_measured_contact_even_before_first_wheel_feedback():
    frame = view(fill=0)
    route = GlobalRoute("run", (1, 1), 4, 1, START, (Segment(2., 0.),), 10.5)
    assert review_committed_view(route, START, None, frame, NOW)[0] == "unavailable"
    paint(frame, 2.6, 2.8, -.05, .05, 1)
    state, hit = review_committed_view(route, START, None, frame, NOW)
    assert state == "blocked" and hit.frame is frame


def test_measured_cell_inside_picture_blocks_even_when_part_of_vehicle_is_outside():
    frame = replace(view(), origin=(0., -4.))
    paint(frame, 3., 3.3, 2., 2.5, 0)
    route = GlobalRoute("run", (1, 1), 4, 1, START, (Segment(.4, 0.),), 10.5)
    still = RouteProgress(route, START, 0, 0., 9.98, 0., 0., 0., 60.)
    assert review_committed_view(route, START, still, frame, NOW) == ("clear", None)
    paint(frame, 1.27, 1.32, -.04, .04, 1)
    for motion in (None, still):
        state, hit = review_committed_view(route, START, motion, frame, NOW)
        assert state == "blocked" and hit.blocks(START, route.segments, .1)
    moving = replace(still, acknowledged_motion=(.4, 0., 20.))
    state, hit = review_committed_view(route, START, moving, frame, NOW)
    assert state == "braking_blocked" and hit.frame is frame


def test_empty_arc_query_keeps_map_edges_and_first_hit(monkeypatch):
    from attue import swept_geometry as sweep

    origin = (-2., -2.)
    grid = np.zeros((100, 100), bool)
    queries = []

    def patch(r0, r1, c0, c1):
        queries.append((r0, r1, c0, c1))
        return grid[r0:r1, c0:c1]

    def first(pose, distance, angle, *, visible=False):
        return sweep.first_contact(patch, grid.shape, origin, .05, pose, distance, angle, 1.,
                                   clearance=.10, inspect_visible_portion=visible)

    start = (0., 0., 0.)
    assert first(start, .9, -.12) is None and len(queries) == 1
    # A wide sweep at the edge still inspects the visible cells and reports
    # leaving the map. A genuine obstacle must retain its row and substep.
    assert first((2.3, 0., 0.), .7, .2, visible=True) == 'outside_map'
    grid[40, 74] = True
    witness = first(start, .9, -.12)
    assert witness[:2] == (40, 74)
    monkeypatch.setattr(sweep, 'sweep_world_bounds', lambda *_: (-10., -10., 10., 10.))
    assert first(start, .9, -.12) == witness
