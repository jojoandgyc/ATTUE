from dataclasses import replace
import math
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from attue.perception import GRID_SHAPE
from attue.planner import Segment
from attue.start_area import StartArea
from attue.swept_geometry import MEASURED_BODY
from attue.unified_continuation import NearContact, RouteProgress, near_braking_contact
from attue.unified_execution import GlobalRoute
from attue.unified_local import pending_route_contact, check_current_leg
from attue.unified_routes import UnifiedRoutePlanner
from attue.unified_session import UnifiedNavigation
from test_unified_routes import SCOPE, START, frame, goal, wait_for


def logged_planner(now, rows):
    # Use the production log filter while the route publisher is healthy.
    nav = SimpleNamespace(_motion_route_published=True, _last_route_at=now[0],
                          log=SimpleNamespace(emit=lambda event, **row: rows.append((event, row))))
    return UnifiedRoutePlanner(clock=lambda: now[0],
                               trace=lambda *args, **kw: UnifiedNavigation._route_trace(nav, *args, **kw))


@pytest.mark.parametrize("gap", [False, True])
def test_fusion_releases_sparse_contact_using_depth_at_its_measured_height(gap):
    from test_static_depth_history import CELL, FAR, SLEEVE, exposure

    rows = []
    planner = logged_planner([10.], rows)
    if gap:
        bridge = SimpleNamespace(start_s=9.93, end_s=9.97)
        planner._wheel_world = SimpleNamespace(recent_wheel_bridges=lambda *args: (bridge,))
    source = exposure(9.9, [SLEEVE])
    contact = NearContact.measured(source, *CELL)
    later = replace(exposure(10., depth=FAR), source_depth_valid=True)
    assert not contact.cleared_by(later)
    with planner._cv:
        planner._bind_epoch(SCOPE)
        planner._set_near_contact(contact, "blocked", source)
    planner.start()
    try:
        planner.submit_map(later, epoch=SCOPE)
        wait_for(lambda: planner._map_revision == 1)
        if gap:
            assert planner._near_contact is contact
            return
        assert planner._near_contact is None
        assert any(event == "attue_near_contact" and row.get("reason") == "registered_depth_behind_contact"
                   and row["evidence_cap"] == later.cap for event, row in rows)
    finally:
        planner.close()


def test_height_clearance_covers_all_measured_sources_of_the_retained_contact():
    from test_static_depth_history import CELL, FAR, LEG, SLEEVE, exposure

    old = exposure(1., [SLEEVE, LEG])
    hit = NearContact.measured(old, *CELL)
    partial = FAR.copy()
    partial[47:] = 2000  # same column, chair leg still present below the sleeve
    for depth in (partial, np.zeros_like(FAR)):
        assert hit.clearance_evidence(exposure(2., depth=depth), check_height=True) is None
    # Occupancy from another measured object vetoes clearing even if all
    # the original samples have since been seen through at their heights.
    assert hit.clearance_evidence(exposure(2., depth=FAR, cell_value=1), check_height=True) is None
    clear = exposure(2., depth=FAR)
    assert hit.clearance_evidence(clear, check_height=True) == "registered_depth_behind_contact"
    assert hit.clearance_evidence(clear, check_height=False) is None
    for source in (replace(old, static_depth_samples=None), replace(old, dynamic=old.cells == 1),
                   replace(old, person_edges=SimpleNamespace(cells=np.array([CELL])))):
        assert NearContact.measured(source, *CELL).clearance_evidence(clear, check_height=True) is None


def test_retained_contact_trace_distinguishes_repeat_replacement_and_epoch_clear():
    rows = []
    planner = logged_planner([10.], rows)
    source = replace(frame(at=9.9), pose=(1., 2., math.pi/2))
    source.cells[52, 43] = 1
    source = replace(source, static=source.cells, dynamic=source.cells == 1)
    hit = NearContact.measured(source, 52, 43)
    other = replace(frame(), pose=source.pose, cap=111)
    other.cells[52, 44] = 1
    new = NearContact.measured(other, 52, 44)
    with planner._cv:
        assert planner._bind_epoch(SCOPE)
        assert planner._set_near_contact(hit, "blocked", source) is hit
        assert planner._set_near_contact(replace(hit), "blocked", source) is hit
        assert planner._global_replan == 1
        planner._set_near_contact(new, "candidate_obstructed", other)
        assert planner._bind_epoch((SCOPE[0], SCOPE[1] + 1))
        assert planner._global_replan == 3 and planner._near_contact is None
    assert all(event == "attue_near_contact" for event, _ in rows)
    first, replacement, ending = [row for _, row in rows]
    assert [row["phase"] for _, row in rows] == ["retained", "replaced", "cleared"]
    assert (first["cap"], first["cell_rc"], first["expires_at"]) == (99, (52, 43), 21.9)
    assert first["world_xy_m"] == pytest.approx((.75, 4.35))
    assert first["layers"] == ["static", "dynamic"]
    assert replacement["previous"]["cap"] == 99 and replacement["evidence_cap"] == 111
    assert replacement["previous"]["end_reason"] == "superseded"
    assert ending["cap"] == 111 and ending["epoch"] == SCOPE
    assert ending["reason"] == "coordinate_epoch_changed" and ending["evidence_cap"] is None


@pytest.mark.parametrize("clear", ["later_free", "clock_only"])
def test_contact_release_wakes_planning_and_identifies_clearing_frame(clear):
    now = [10.]
    rows = []
    planner = logged_planner(now, rows)
    source = frame(at=9.9)
    source.cells[50, 35] = 1
    hit = NearContact.measured(source, 50, 35)
    with planner._cv:
        planner._bind_epoch(SCOPE)
        planner._set_near_contact(hit, "blocked", source)
    planner.start()
    try:
        if clear == "later_free":
            # Valid far-depth returns can leave this particular patch unobserved.
            assert planner.submit_map(replace(frame(at=9.95, fill=-1), source_depth_valid=True), epoch=SCOPE)
            wait_for(lambda: planner._map_revision == 1)
            assert planner._near_contact is hit
            assert planner.submit_map(frame(at=10.), epoch=SCOPE)
        else:
            now[0] = hit.expires_at
        wait_for(lambda: planner._near_contact is None)
        changes = [row for event, row in rows if event == "attue_near_contact"]
        assert len(changes) == 2 and planner._global_replan == 2
        ending = changes[-1]
        assert ending["cap"] == source.cap and ending["cell_rc"] == (50, 35)
        if clear == "later_free":
            assert (ending["phase"], ending["reason"], ending["evidence_cap"]) == (
                "cleared", "new_full_evidence_free", 100)
        else:
            assert (ending["phase"], ending["reason"], ending["evidence_cap"]) == (
                "expired", "retention_elapsed", None)
    finally:
        planner.close()


def test_full_depth_clearance_survives_a_concurrent_old_braking_recheck(monkeypatch):
    now = [10.]
    rows = []
    planner = logged_planner(now, rows)
    source = frame(at=9.9)
    source.cells[50, 30] = 1
    hit = NearContact.measured(source, 50, 30)
    captured, release, retried = threading.Event(), threading.Event(), threading.Event()

    def slow_brake_check(progress, view, at, clearance, *, retained_contact):
        result = near_braking_contact(progress, view, at, clearance, retained_contact=retained_contact)
        if result is hit:
            captured.set()
            assert release.wait(3.)
        elif release.is_set() and retained_contact is None:
            retried.set()
        return result

    monkeypatch.setattr("attue.unified_routes.near_braking_contact", slow_brake_check)
    planner.submit(goal(), None, session_id="run", epoch=SCOPE, pose=START)
    planner.set_motion(RouteProgress(None, START, 0, 0., 9.99, .10, 0., 8., 60., scope=("run", SCOPE)))
    with planner._cv:
        planner._set_near_contact(hit, "active_route_obstructed", source)
    planner.submit_near_map(replace(frame(at=9.95, fill=-1), source_depth_valid=True), epoch=SCOPE)
    planner.start()
    try:
        assert captured.wait(2.)
        assert planner.submit_map(frame(at=10.), epoch=SCOPE)
        wait_for(lambda: planner._near_contact is None)
        release.set()
        assert retried.wait(2.)
        assert planner._near_contact is None
        assert [row["phase"] for event, row in rows if event == "attue_near_contact"] == ["retained", "cleared"]
    finally:
        release.set()
        planner.close()


@pytest.mark.parametrize("measured_free", [False, True])
def test_only_measured_free_cells_can_release_a_near_contact_in_the_operator_start_strip(measured_free):
    pose = (0., 0., 0.)
    nav = SimpleNamespace(world=SimpleNamespace(pose_at=lambda *a, **kw: pose), moved=threading.Event(),
                          start_area=StartArea(1.4, MEASURED_BODY), recorder=None, pointcloud=None)
    cells = np.full(GRID_SHAPE, -1, dtype=np.int8)
    cells[80, 100] = 0  # far returns with an unobserved patch right by the chassis
    rc = 80, 35
    if measured_free:
        cells[rc] = 0
    packet = SimpleNamespace(prepared_layers=(cells, cells.copy(), np.zeros_like(cells, bool), None),
                             depth_exposure_s=10., cap=100)
    full = UnifiedNavigation._grid(nav, packet, SCOPE)
    assert full.cells[rc] == 0  # operator or sensor evidence supports the startup map
    assert (full.observed_cells[rc] == 0) == measured_free
    wall = cells.copy()
    wall[rc] = 1
    prior = replace(full, cells=wall, static=wall, cap=95, stamp=9.5, measured_cells=None)
    contact = NearContact.measured(prior, *rc)
    route = GlobalRoute("run", SCOPE, 1, 1, START, (Segment(.40, 0.),), 11.)
    stopped = RouteProgress(route, START, 0, 0., 10., 0., 0., 0., 60.)
    assert contact.cleared_by(full) == measured_free
    recent_contact = check_current_leg(stopped, START, route.segments[0], full, None, 10.,
                                       clearance=.1, sources=(prior,))[2]
    publication_contact = pending_route_contact(route, START, None, [(prior, 11.), (full, 11.)], 10.)
    assert (recent_contact is None) == measured_free
    assert (publication_contact is None) == measured_free


@pytest.mark.parametrize("sibling_unobserved", [False, True])
def test_late_near_hit_uses_newer_full_evidence_only_on_the_cleared_cells(sibling_unobserved):
    rows = []
    planner = logged_planner([10.], rows)
    # The full raster finishes first. It has explicit free evidence at the
    # first contact and either free or unknown at the second occupied patch.
    full = frame(at=9.95)
    full.cells[50, 31] = -1 if sibling_unobserved else 0
    near = frame(at=9.92)
    near.cells[50, 30:32] = 1
    planner.start()
    try:
        planner.submit(goal(), full, session_id="run", epoch=SCOPE, pose=START)
        wait_for(lambda: planner.latest() is not None)
        planner.submit_near_map(near, epoch=SCOPE)
        planner.set_motion(RouteProgress(planner.latest(), START, 0, 0., 9.99, .10, 0., 8., 60.,
                                         scope=("run", SCOPE)))
        wait_for(lambda: any(r["phase"] == "near_check_timing" for _, r in rows))
        if sibling_unobserved:
            assert planner._near_contact.column == 31 and planner._near_contact.frame is near
        else:
            assert planner._near_contact is None
            assert any(r.get("candidate_reason") == "new_full_evidence_free" for _, r in rows)
    finally:
        planner.close()
