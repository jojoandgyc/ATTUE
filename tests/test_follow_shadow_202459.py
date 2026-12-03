"""Counterfactual live telemetry and recorded write-before-STOP regression."""
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from attue.live_board import clocked_loop
from attue.live_follow_shadow import LiveFollowShadow
from attue.live_sensor import LiveSensorHub
from scripts.audit_follow_stalls import _window
from scripts.replay_follow_shadow import replay
import test_attue_known_partial_recovery as wire_fixture
import test_follow_shadow as follow_fixtures
from test_follow_shadow import Model, OWNER, grid


RUN=Path(__file__).resolve().parents[1]/"runs/run_20261125_202459_060da3d4"


@lru_cache(maxsize=1)
def events():
    result=defaultdict(list)
    with (RUN/"events.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads,stream):
            result[row["event"]].append(row)
    return result


@unittest.skipUnless((RUN/"events.jsonl").is_file(),"requires the 20:24:59 ATTUE recording")
class RecordedFollowShadowTest(unittest.TestCase):
    def test_actual_prewrite_cases_preserve_history_without_preserving_motion(self):
        log=events()
        reasons=("ir_stale","edge_metric_unavailable","localization_restarting","wheel_history_gap")
        for reason in reasons:
            with self.subTest(reason=reason):
                veto=next(r for r in log["attue_pair_withdrawn"] if r["stage"]=="before_first_speed"
                          and r["reason"]==reason)
                self.assertFalse(veto["feedback_history_retained"])
                last=next(x for x in reversed(log["attue_feedback"]) if x["emitted_at"]<veto["emitted_at"])
                self.assertIs(veto["motor_diagnostics"]["rx_uncertain"],False)
                case=wire_fixture.fixture(phase="first",reason=reason)
                clock=case.clock
                clock.now=veto["emitted_at"]
                case.exe._pair_guard_passed=False
                case.exe.history[:]=[(last["sampled_at"],last["left_rpm"],last["right_rpm"],True)]
                before=tuple(case.exe.history)
                # Use the recorded decision and feedback clocks through the
                # pinned drive's actual callbacks, with fake serial only.
                def once():
                    case.exe.tick=lambda: setattr(clock,"stopped",True)
                    goal=wire_fixture.MotionIntent(case.exe.sequence,"FOLLOW",1,-1,1,clock(),
                                                   clock()+.3,"arc_left",capture_id=2)
                    case.motor.write(goal)
                case.exe.tick=once
                with patch("time.monotonic",clock):
                    clocked_loop(case.exe,case.sensors,clock,
                        SimpleNamespace(cancel=wire_fixture.MotionWriteCancelled,feedback=wire_fixture.MotorFeedbackRecovering),
                        case.trace,duration=.12,clock=clock)
                keep=reason!="wheel_history_gap"
                self.assertEqual(tuple(case.exe.history),before if keep else ())
                self.assertEqual(bool(case.exe.state.invalidations),not keep)
                self.assertEqual(case.exe.last_pair,(0,0))
                self.assertFalse(any(op[0]=="speed" and op[2] for op in case.wire.operations))
                self.assertEqual(case.wire.operations[-2:],[('stop','right',1),('stop','left',1)])
                row=next(x for kind,x in case.trace.rows if kind=="attue_pair_withdrawn")
                self.assertEqual((row["stage"],row["feedback_history_retained"]),("before_first_speed",keep))

    def test_sparse_raw_inputs_do_not_prove_the_8_second_stop_was_avoidable(self):
        log=events()
        start=log["attue_start"][0]["emitted_at"]
        window=_window(log,start,46.30,54.62)
        self.assertEqual((window["plans"],window["non_hold_valid_at_publication"],
                          window["executions_admitted"],window["nonzero_dual_ack"]),(40,15,1,0))
        self.assertAlmostEqual(window["first_nonzero_dual_ack_after_window_s"],54.667,places=3)
        report=replay(RUN,1330,1568,wheel_model=Model())
        self.assertEqual(report["motor_writes"],0)
        self.assertEqual(report["recorded"]["images"],239)
        self.assertEqual(len(report["recorded"]["plan_caps"]),40)
        self.assertEqual(report["preview_outcomes"],{"target_depth_not_archived":32,
            "edge_target_requires_normal_controller":4,"stale_or_future_observation":1,
            "outside_direct_follow_cone":2})


class WithdrawalSafetyTest(unittest.TestCase):
    def test_ir_veto_after_right_ack_cannot_reuse_prewrite_history(self):
        case=wire_fixture.fixture(reason="ir_stale",phase="left")
        old=(2.99,6.,7.,True)
        case.exe.history.append(old)
        wire_fixture.writer(case)
        row=next(x for kind,x in case.trace.rows if kind=="attue_pair_withdrawn")
        self.assertEqual((row["stage"],row["feedback_history_retained"]),("after_first_speed",False))
        self.assertEqual(case.wire.operations[:5],[("speed","right",-7),("speed","right",0),
            ("speed","left",0),("stop","right",1),("stop","left",1)])
        self.assertEqual(len(case.confirmations),1)
        self.assertTrue(all(x["timestamp"]>old[0] for x in case.confirmations[0][3]))

    def test_write_free_case_requires_fresh_accepted_samples_and_healthy_link(self):
        from attue.pair_withdrawal import GuardedPairWithdrawal, keep_wheel_history
        case=wire_fixture.fixture(phase="first",reason="localization_restarting")
        case.exe._pair_guard_passed=False
        with patch("time.monotonic",case.clock), self.assertRaises(GuardedPairWithdrawal) as raised:
            case.exe.tick()
        snapshot=case.motor.diagnostics()
        history=((3.,0.,0.,True),)
        self.assertTrue(keep_wheel_history(case.motor,raised.exception,snapshot,history,3.01))
        for diagnostics,rows,now in ((snapshot,history,3.16),
                (snapshot,((3.,0.,0.,False),),3.01),
                (dict(snapshot,rx_uncertain=True),history,3.01),
                (dict(snapshot,first_fault="timeout"),history,3.01)):
            self.assertFalse(keep_wheel_history(case.motor,raised.exception,diagnostics,rows,now))


class LiveFollowShadowTest(unittest.TestCase):
    def setUp(self):
        self.now=10.14
        self.hub=LiveSensorHub({},clock=lambda:self.now)
        self.hub.generation=1
        self.hub._target_head=(1300,10.1,OWNER)
        self.hub.operator(None)
        self.hub.infrared(None,10.13)
        self.people=[follow_fixtures.FollowShadowTest.person]
        self.wheels=follow_fixtures.FollowShadowTest.wheels
        self.floor=-float('inf')
        self.state=None
        self.ready=grid()
        self.rows=[]
        self.shadow=LiveFollowShadow(self.hub,lambda:(self.ready,self.people,self.wheels,self.floor,self.state),
            Model(),SimpleNamespace(emit=lambda k,**v:self.rows.append((k,v))),camera_xy=(1.,0.),
            follow_distance=1.4,deceleration_rpm_s=60.,clock=lambda:self.now)

    def test_uses_latest_observation_and_reports_without_an_execution_object(self):
        self.assertEqual(self.shadow.sample().preview_rpm,(12,12))
        self.assertEqual(self.shadow.sample().status,"preview_only")
        self.assertEqual(len(self.rows),1)
        self.assertIs(self.rows[0][1]['actuation'],False)
        self.assertEqual(self.rows[0][1]['feedback_at'],10.10)
        self.people.append(replace(self.people[0],cap=1301,exposure_s=10.11,published_s=10.13,
                                   status="mixed_torso_depth",xy=None))
        preview=self.shadow.sample()
        self.assertEqual((preview.status,preview.target_cap,preview.preview_rpm),
                         ("waiting_for_registered_target",1301,(0,0)))
        self.assertFalse(hasattr(preview,"plan"))

    def test_feedback_fence_ir_and_target_owner_are_not_relaxed(self):
        self.floor=10.105
        self.assertEqual(self.shadow.sample().status,"source_before_feedback_boundary")
        self.assertIsNone(self.rows[-1][1]['feedback_at'])
        self.floor=-float('inf')
        self.hub.infrared("front_ir",10.135)
        self.assertEqual(self.shadow.sample().status,"front_ir")
        self.hub.infrared(None,10.135)
        self.hub._target_head=(1301,10.12,(1,2,3))
        self.assertEqual(self.shadow.sample().status,"waiting_for_registered_target")
        self.hub.operator("gesture_paused")
        self.assertEqual(self.shadow.sample().status,"gesture_paused")

    def test_reference_obstacle_and_unknown_space_keep_the_preview_stationary(self):
        for current,status in ((grid(hit=True),"measured_contact"),(grid(-1),"unknown_swept_space"),
                               (grid(unresolved=True),"measured_contact_alignment_unavailable")):
            self.ready=current
            outcome=self.shadow.sample()
            self.assertEqual((outcome.status,outcome.preview_rpm),(status,(0,0)))

    def test_permission_change_during_sweep_never_reports_success(self):
        from attue.follow_shadow import preview_follow

        def sweep(*args,**kwargs):
            result=preview_follow(*args,**kwargs)
            self.hub.operator("gesture_paused")
            return result
        with patch("attue.live_follow_shadow.preview_follow",side_effect=sweep):
            self.assertEqual(self.shadow.sample().status,"gesture_paused")
        self.assertEqual(self.rows[0][1]["preview_rpm"],(0,0))


if __name__=='__main__':
    unittest.main()