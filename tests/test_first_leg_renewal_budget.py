"""Checked first-edge extensions when the wheel/brake budget is low."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from attue.planner import Pose, Segment
from attue.unified_execution import ExecutionBudget, GlobalRoute
from attue.unified_routes import UnifiedRoutePlanner
from test_unified_first_leg import CONTEXT, stopped
from test_unified_routes import SCOPE, START, frame, goal, wait_for


def test_deliver_real_extension_before_thirty_percent_and_before_stopping():
    published, clock = [], [10.]
    planner = UnifiedRoutePlanner(published.append, clock=lambda: clock[0])
    planner.start()
    try:
        planner.submit(goal(), None, **CONTEXT)
        planner.set_motion(stopped(9.99))
        planner.submit_near_map(frame(at=9.98), epoch=SCOPE)
        wait_for(lambda: len(published) == 1)
        original = published[0]
        clock[0] = 10.55
        budget = ExecutionBudget(.24, 0., .04, 0., 2., serial_handoff_s=.08)
        planner.set_motion(stopped(10.54, route=original, pose=Pose(.06, 0., 0.), fraction=.20,
                                   velocity=.1, peak_rpm=8., acknowledged_motion=(.1, 0., 8.),
                                   execution_budget=budget))
        planner.submit_near_map(frame(at=10.53), epoch=SCOPE)
        wait_for(lambda: len(published) == 2)
        extension = published[1]
        assert extension.reason == original.reason == 'global_first_leg'
        assert extension.start == Pose(.06, 0., 0.)
        assert extension.segments == original.segments == (Segment(.30, 0.),)
        assert extension.valid_until >= original.valid_until
        assert planner.error is None
    finally:
        planner.close()


@pytest.mark.parametrize('original,offered,seconds,until,expected', [
    (Segment(.30, 0.), Segment(.30, 0.), .40, 11., False),  # no delivery pressure
    (Segment(.30, 0.), Segment(.24, 0.), .10, 11., False),  # same endpoint
    (Segment(.30, 0.), Segment(.20, 0.), .10, 11., False),  # would shorten it
    (Segment(.30, 0.), Segment(.30, .35), .10, 11., False),  # divergent curve
    (Segment(.30, 0.), Segment(.30, 0.), .10, 10.3, False),  # shorter validity
    (Segment(-.30, 0.), Segment(-.30, 0.), .10, 11., True),
    (Segment(0., .25), Segment(0., .25), .10, 11., True),
    (Segment(0., .25), Segment(0., -.25), .10, 11., False),
])
def test_early_renewal_adds_compatible_travel_or_turn(original, offered, seconds, until, expected):
    planner = UnifiedRoutePlanner()
    planner._scope, planner._physical_epoch = ('run', SCOPE), SCOPE
    destination = goal()
    if not original.distance:
        destination = replace(goal(kind='search', xy=(0., 0.)), heading=.65)
    current = GlobalRoute('run', SCOPE, 1, 1, START, (original,), 10.6,
                          reason='global_first_leg', source_goal=destination)
    pose = original.advance(START, .20)
    budget = ExecutionBudget(abs(original.distance)*.8, abs(original.angle)*.8, 0., 0., seconds, .05)
    motion = stopped(10., route=current, fraction=.20, pose=pose, execution_budget=budget)
    candidate = SimpleNamespace(segment=offered, start=pose, deadline=until, clearance=current.clearance_m)
    assert planner._needs_first_leg(current, SimpleNamespace(goal=destination), motion, candidate, 10.) == expected
