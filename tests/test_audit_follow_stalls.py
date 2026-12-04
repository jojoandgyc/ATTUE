"""Read-only field baseline for the next matched ATTUE follow run."""
from pathlib import Path
from collections import defaultdict
import unittest

from scripts.audit_follow_stalls import (
    _acknowledged_motion, _forward_follow_wait, _forward_response, _metric_follow_distance, audit,
)


def test_follow_distance_uses_camera_offset_and_fresh_distinct_forward_points():
    rows = defaultdict(list)
    base = dict(mode="follow", evidence_kind="metric", session="one", epoch=[1, 0],
                pose=[0.,0.,0.], target_xy=[2.4,0.], valid_until=7., follow_distance_m=1.4)
    rows["attue_world_target"] = [
        dict(base, cap=1, evidence_at=.9, emitted_at=1.),
        dict(base, cap=1, evidence_at=.9, emitted_at=1.1),
        dict(base, cap=2, evidence_at=2., emitted_at=2.1, target_xy=[2.9,0.]),
        dict(base, cap=3, evidence_at=2.5, emitted_at=2.6, target_xy=[2.4,.5]),
        dict(base, cap=4, evidence_at=3., emitted_at=4., valid_until=3.5),
    ]
    result = _metric_follow_distance(rows, 1., 5., {"camera_x_m": 1., "camera_y_m": 0.})
    assert result["samples"] == 2
    assert result["median_camera_range_m"] == 1.65
    assert result["fraction_within_band"] == .5


def test_forward_response_uses_the_wire_interval_and_counts_unreached_steps():
    changes = [(at, pair, None, None) for at, pair in (
        (.9, (0, 0)), (1., (12, 14)), (1.2, (12, 14)), (1.5, None),
        (2., (14, 14)), (2.4, (0, 0)), (3., (-12, 12)), (4., (99, 99)))]
    feedback = [(.95, 5, 5), (1.1, 11, 6), (1.25, 10, 13), (1.49, 12, 14),
                (1.5, 0, 0), (1.9, 8, 9), (2.3, 13, 10), (2.4, 14, 14)]
    result = _forward_response(changes, feedback, [r[0] for r in feedback], 3.9)
    assert result == dict(forward_holds_at_least_350ms=2, wheel_samples_after_250ms=6,
                          median_abs_error_rpm=1., forward_steps_at_least_5rpm=2,
                          steps_observed_within_2rpm=1, median_first_observed_within_2rpm_ms=250.)


def test_forward_follow_wait_splits_on_wire_goal_expiry_scope_and_request_changes():
    events = defaultdict(list)
    goal = dict(mode="follow", evidence_kind="metric", session="one", epoch=[1, 0],
                station_xy=[1., 0.], valid_until=5.)
    events["attue_world_target"] = [
        dict(goal, emitted_at=0.), dict(goal, emitted_at=2., evidence_kind="visible_bearing"),
        dict(goal, emitted_at=3.), dict(goal, emitted_at=6., epoch=[1, 1], valid_until=9.),
        dict(goal, emitted_at=7., session="two", valid_until=9.),
        dict(goal, emitted_at=8., valid_until=10.),
    ]
    tick = dict(session="one", epoch=[1, 0], pose=[0., 0., 0.], requested_pair=[0, 0], reason="route_expired")
    events["attue_route_tracking"] = [
        dict(tick, emitted_at=0.5), dict(tick, emitted_at=3.75, requested_pair=[3, 4], reason="tracking"),
        dict(tick, emitted_at=8.5, pose=[2., 0., 0.]),
    ]
    stops = [dict(start_at=1.5, end_at=4.5), dict(start_at=5.5, end_at=9.)]
    result = _forward_follow_wait(events, 1., 9., stops)
    assert result == dict(station_ahead_s=3.5, zero_ack_s=2.5,
                          zero_request_by_reason_s={"route_expired": 1.25},
                          nonzero_request_during_zero_ack_s=1.25)


def test_wire_intervals_begin_with_motion_and_include_rollback_without_double_count():
    rows = defaultdict(list)
    def write(seq, at, pair, ack=True):
        rows["attue_tick"].append(dict(sequence=seq, cap=seq, t=at-.01, reason="tracking"))
        rows["attue_write"].append(dict(sequence=seq, left_rpm=pair[0], right_rpm=pair[1],
            receipt=dict(kind="speed" if any(pair) else "stop", acknowledged=ack,
                         dispatched=True, completed_at=at)))
    write(1, 1., (0, 0))
    write(2, 2., (-3, 3))
    rows["attue_guarded_partial_recovery"].append(dict(phase="rollback_acknowledged",
        stopped_at=2.5, cap=3, reason="scope_changed", stop_acks=[20, 21]))
    write(4, 3., (0, 0))
    write(5, 3.2, (70, 80), ack=False)
    rows["attue_guarded_partial_stop_feedback"].append(dict(sampled_at=3.1, left_rpm=0, right_rpm=0))
    write(6, 4., (12, 14))
    write(7, 5., (0, 0))
    rows["attue_recovery"].append(dict(phase="begin", emitted_at=5.25))
    write(8, 6., (0, 0))
    rows["attue_session_stop"].append(dict(emitted_at=7.))
    # An ACK after termination cannot lengthen or close a runtime stop.
    write(9, 7.1, (80, 80))
    audit = _acknowledged_motion(rows)
    assert audit["zero_transitions"] == 2 and audit["zero_ack_seconds"] == 1.75
    first, second = audit["episodes"]
    assert first["cap"] == 3 and first["next_nonzero_ack"] == 4.
    assert first["observed_double_zero"] and first["encoder_samples"] == 1
    assert second["end_reason"] == "feedback_link_recovery" and second["next_nonzero_ack"] is None
    assert audit["forward_pair_mean_ack"]["peak_rpm"] == 13


RUN=Path(__file__).resolve().parents[1]/"runs/run_20261125_162703_5929662e"


@unittest.skipUnless((RUN/"events.jsonl").is_file(),"requires the original 2026-11-25 field run")
class FollowStallAuditTest(unittest.TestCase):
    def test_baseline_keeps_stop_reasons_and_two_recovery_phases_separate(self):
        result=audit(RUN)
        self.assertEqual((result["zero_requests"],result["control_ticks"]),(593,724))
        self.assertEqual((result["feedback_zero_samples"],result["feedback_samples"]),(264,384))
        self.assertEqual(result["zero_reasons"]["awaiting_route"],166)
        self.assertEqual(result["zero_reasons"]["wheel_history_gap"],153)
        self.assertAlmostEqual(result["longest_zero_request_s"],12.418,places=2)
        longest=max((v for v in result["wheel_gap_recovery"] if v["new_route_after_evidence_s"] is not None),
                    key=lambda v:v["new_route_after_evidence_s"])
        self.assertAlmostEqual(longest["evidence_recovered_s"],.464,places=2)
        self.assertAlmostEqual(longest["new_route_after_evidence_s"],6.490,places=2)
        self.assertEqual(result["terminal"]["mechanical_stillness"],"unknown")


if __name__=="__main__":
    unittest.main()
