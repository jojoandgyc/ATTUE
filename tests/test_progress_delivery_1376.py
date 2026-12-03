"""Synthetic clear/obstructed near views with an odometry clock and a paired bus simulator."""
from dataclasses import replace

import pytest

from test_feedback_progress_1376 import Bench
from test_unified_routes import START, frame, goal, wait_for


@pytest.mark.parametrize('obstructed', [False, True])
def test_near_worker_and_wire_after_five_deferred_pairs(tmp_path, obstructed):
    b = Bench(tmp_path)
    bus = []

    def write(intent):
        # Advance both guarded registers and acknowledge only after both return.
        if not intent.stop:
            b.ctl.guard(intent, pair_start=True)
            b.ctl._pair_guard_passed = True
        bus.append((intent.sequence, 'right', intent.right_rpm, b.clock()))
        b.clock.wait(.004)
        if not intent.stop:
            b.ctl.guard(intent)
        bus.append((intent.sequence, 'left', intent.left_rpm, b.clock()))
        b.clock.wait(.004)
        b.wire.sent.append(intent)
        return dict(kind='stop' if intent.stop else 'speed', acknowledged=True, dispatched=True,
                    completed_at=b.clock())

    b.wire.write = write
    session, epoch, _ = b.nav.motion_scope(b.clock())
    b.routes.start()
    try:
        b.sample(10., (0, 0))
        b.ctl.tick()   # Establish the actual stopped pair before the first checked route.
        b.sample(10.02, (0, 0))
        b.routes.submit(replace(goal(xy=(.65, 0.)), epoch=epoch), None,
                        session_id=session, epoch=epoch, pose=START)
        b.routes.submit_near_map(frame(at=10.01), epoch=epoch)
        wait_for(lambda: b.routes.latest() is not None)
        first = b.routes.latest()
        assert first.reason == 'global_first_leg'

        for stamp, rpm in [(10.06, 0), (10.12, 5), (10.18, 11)]:
            b.sample(stamp, (rpm, rpm))
            b.ctl.tick()
        assert b.ctl._acknowledged_route is first
        ack = b.ctl.last_pair
        writes_before_defer = len(bus)
        for stamp in (10.24, 10.31, 10.38, 10.45, 10.52):
            b.sample(stamp, (16, 16))
            b.ctl.feedback_slot_at = b.clock()
            with pytest.raises(RuntimeError, match='feedback_refresh_before_pair') as defer:
                b.ctl.tick(reserve_feedback=True)
            assert not defer.value.partial and b.ctl.last_pair == ack
        assert len(bus) == writes_before_defer

        assert b.clock() - b.ctl.last_write > .15
        b.sample(10.56, (16, 16))
        latest = b.assert_motion(10.56, (16, 16), ack)
        assert latest.route is first and b.routes.latest() is first
        view = frame(at=10.55)
        if obstructed:
            # A row of positive cells directly across the measured braking sweep.
            view.cells[47:54, 28:32] = 1
        b.routes.submit_near_map(view, epoch=epoch)
        wait_for(lambda: b.routes.latest().revision > first.revision)
        replacement = b.routes.latest()
        b.ctl.feedback_slot_at = b.clock() + .10
        b.ctl.tick(reserve_feedback=True)
        last = b.wire.sent[-1]
        assert [row[1] for row in bus[-2:]] == ['right', 'left']
        assert bus[-2][0] == bus[-1][0] == last.sequence
        assert b.clock() < first.valid_until and b.routes.error is None
        if obstructed:
            assert replacement.reason == 'near_route_obstructed' and not replacement.segments and last.stop
            assert b.ctl.last_pair == (0, 0) and b.ctl._acknowledged_route is None
        else:
            assert replacement.reason == 'global_first_leg' and replacement.segments
            wait_for(lambda: any(e == 'attue_route_plan' and r.get('phase') == 'first_leg_published'
                                 and r['route_revision'] == replacement.revision and r['source_cap'] == view.cap
                                 for e, r in b.log.events))
            assert replacement.start.x > first.start.x + .03
            assert min(b.ctl.last_pair) > 0 and b.ctl._acknowledged_route is replacement
            assert b.routes._executing == replacement.revision
            assert all(not intent.stop for intent in b.wire.sent[1:])
            assert b.nav.world.pose_at(b.clock())[0] < first.segments[0].advance(first.start).x
    finally:
        b.routes.close()
