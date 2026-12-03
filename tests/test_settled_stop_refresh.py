"""Exercise confirmed standstill on the normal executor entry with an in-memory link."""
import pytest

from test_feedback_progress_1376 import Bench


def waiting(tmp_path):
    bench = Bench(tmp_path)
    bench.sample(10., (0, 0))
    bench.ctl.tick()
    assert bench.wire.sent[-1].reason == "awaiting_route"
    return bench


def test_settled_heartbeat_coalesces_only_until_half_second_from_real_stop(tmp_path):
    b = waiting(tmp_path)
    ack = b.ctl.last_write
    for dt in (.09, .18, .27, .36, .45, .49):
        b.sample(ack + dt, (0, 0), age=.001)
        b.ctl.tick()
    assert len(b.wire.sent) == 1
    assert b.ctl.last_write == ack
    assert b.ctl.last_pair == (0, 0)
    b.sample(ack + .51, (0, 0))
    b.ctl.tick()
    assert len(b.wire.sent) == 2
    assert b.wire.sent[-1].stop
    assert b.ctl.last_write > ack
    assert b.ctl.confirmed_steady_stop(b.clock(), (*b.nav.motion_scope(b.clock())[:2], "awaiting_route"))


@pytest.mark.parametrize("change", ["one_sample", "coasting", "stale", "gap", "forced",
                                     "parking", "changed_owner", "new_write"])
def test_stop_confirmation_does_not_transfer_to_other_state(tmp_path, change):
    b = waiting(tmp_path)
    ack = b.ctl.last_write
    if change == "gap":
        b.sample(ack + .01, (0, 0))
    elif change != "one_sample":
        b.sample(ack + .10, (0, 0))
    b.sample(ack + .22, (0, 2) if change == "coasting" else (0, 0))
    if change == "stale":
        b.clock.t += .16
    if change == "new_write":
        b.ctl.last_write = ack + .01  # A separate STOP receipt cannot inherit the confirmation.
    if change == "changed_owner":
        scope = b.nav.motion_scope(b.clock())
        b.nav.motion_scope = lambda _t: (scope[0] + "other", *scope[1:])
    b.ctl.tick(force_hold_reason={"forced": "wheel_history_gap", "parking": "following_distance"}.get(change))
    assert len(b.wire.sent) == 2
    assert b.wire.sent[-1].stop


def test_new_route_after_settled_stop_can_start_without_waiting_for_refresh(tmp_path):
    b = waiting(tmp_path)
    ack = b.ctl.last_write
    for dt in (.11, .24):
        b.sample(ack + dt, (0, 0))
        b.ctl.tick()
    assert len(b.wire.sent) == 1
    route = b.offer()
    b.sample(ack + .27, (0, 0))
    b.ctl.tick()
    assert not b.wire.sent[-1].stop
    assert b.ctl._acknowledged_route is route
