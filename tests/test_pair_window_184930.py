"""Reproduce the logged handoff clocks and exercise real guards without hardware."""
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from attue.live_board import clocked_loop
from attue.live_control import PAIR_ADMISSION_WINDOW_S
from attue.live_planner import ALIGN_ACTION
from attue.live_sensor import VisibleBearing
import test_attue_known_partial_recovery as wire_fixture
import test_visible_alignment_executor as alignment


RUN=Path(__file__).resolve().parents[1]/"runs/run_20261125_184930_ade198d4"


@lru_cache(maxsize=1)
def events():
    result=defaultdict(list)
    with (RUN/"events.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads,stream):
            result[row["event"]].append(row)
    return result


def replay_route(row, source):
    # Reconstruct the recorded geometry parameters and source clocks. An
    # obstacle-free synthetic grid isolates the timing test; it is not replay
    # of a complete scene, vehicle trajectory, or collision verdict.
    rgb,dep=row["target_exposure"],row["map_exposure"]
    route=alignment.route_for(dep,target_stamp=rgb,cap=row["cap"],distance=0.,angle=row["angle_rad"],
        epoch=(1,"body_alignment"),owner=tuple(source["owner"]),action=ALIGN_ACTION,ready=row["admitted_at"])
    return replace(route,plan=replace(route.plan,valid_until=row["source_expires_at"],
        bearing_error=source["error_ratio"],bearing_angle_rad=-row["angle_rad"],
        bearing=VisibleBearing(source["person_cap"],1,tuple(source["owner"]),rgb,row["admitted_at"],source["error_ratio"])))


@unittest.skipUnless((RUN/"events.jsonl").is_file(),"requires the 18:49:30 ATTUE recording")
class RecordedPairWindowTest(unittest.TestCase):
    def test_two_actual_pre_write_cancellations_keep_trusted_feedback_and_send_stop(self):
        log=events()
        for cap in (332,1486):
            with self.subTest(cap=cap):
                tick=next(x for x in log["attue_tick"] if x.get("cap")==cap and x["reason"]==ALIGN_ACTION)
                cancelled=next(x for x in log["attue_pair_withdrawn"] if 0<=x["emitted_at"]-tick["t"]<.15)
                last=next(x for x in reversed(log["attue_feedback"]) if x["emitted_at"]<cancelled["emitted_at"])
                case=wire_fixture.fixture(phase="first",reason=cancelled["reason"])
                clock=case.clock
                clock.now=cancelled["emitted_at"]
                # Keep the exact observed sample and cancellation reason. Use
                # the actual driver callbacks with the low-level fake wire.
                case.exe.history[:]=[(last["sampled_at"],last["left_rpm"],last["right_rpm"],True)]
                before=tuple(case.exe.history)
                case.exe._pair_guard_passed=False
                def once():
                    case.exe.tick=lambda: setattr(clock,"stopped",True)
                    goal=wire_fixture.MotionIntent(case.exe.sequence,"FOLLOW",1,-1,1,tick["t"],
                        tick["t"]+.30,ALIGN_ACTION,capture_id=cap)
                    case.motor.write(goal)
                case.exe.tick=once
                with patch("time.monotonic",clock):
                    clocked_loop(case.exe,case.sensors,clock,
                        SimpleNamespace(cancel=wire_fixture.MotionWriteCancelled,feedback=wire_fixture.MotorFeedbackRecovering),
                        case.trace,duration=.12,clock=clock)
                self.assertEqual(tuple(case.exe.history),before)
                self.assertFalse(case.exe.state.invalidations)
                self.assertFalse(any(op[0]=="speed" and op[2] for op in case.wire.operations))
                self.assertEqual(case.wire.operations[-2:],[('stop','right',1),('stop','left',1)])
                row=next(x for event,x in case.trace.rows if event=="attue_pair_withdrawn")
                self.assertEqual((row["stage"],row["feedback_history_retained"]),("before_first_speed",True))

    def test_recorded_alignment_timeouts_with_insufficient_initial_window_are_not_admitted(self):
        log=events()
        admissions={r["execution_id"]:r for r in log["attue_execution_admitted"]}
        rejected=[admissions[r["execution_id"]] for r in log["attue_execution_finished"]
                  if r["reason"]=="execution_timeout" and admissions[r["execution_id"]]["action"]==ALIGN_ACTION]
        self.assertEqual(len(rejected),42)
        acked={r["execution_id"] for r in log["attue_write"] if r["receipt"]["kind"]=="speed"}
        self.assertTrue(all(r["execution_id"] not in acked for r in rejected))
        checked=0
        for r in rejected+[a for a in admissions.values() if a["cap"] in (332,1486) and a["action"]==ALIGN_ACTION]:
            with self.subTest(cap=r["cap"],execution=r["execution_id"]):
                f=alignment.VisibleAlignmentExecutorTest()
                f.setUp()
                source=next(x for x in log["attue_alignment_source"] if x["cap"]==r["cap"]
                            and x["rgb_exposure"]==r["target_exposure"] and x["depth_exposure"]==r["map_exposure"])
                route=replay_route(r,source)
                now=r["consumed_at"]
                f.clock.now=now
                f.ctl.history.clear()
                # Geometry-independent deadline test, with trusted stationary
                # samples; the real recorded feedback is used in the test above.
                f.ctl.history.extend(((r["map_exposure"]-.01,0.,0.,True),(now,0.,0.,True)))
                f.state.route=route
                f.state.bearing=route.plan.bearing
                if r["expires_at"]-now>PAIR_ADMISSION_WINDOW_S:
                    continue  # Excess pre-guard work remains a different case.
                f.ctl.tick()
                self.assertIsNone(f.ctl.execution)
                self.assertTrue(all(i.stop for i in f.motor.commands))
                self.assertEqual([x["reason"] for x in f.log.rows if x["event"]=="attue_candidate_not_admitted"],
                                 ["insufficient_pair_window"])
                checked+=1
        self.assertEqual(checked,43)  # 41 of the 42 plus CAP332 and CAP1486.


class HandoffFallbackTest(unittest.TestCase):
    def test_unusable_alignment_does_not_take_over_a_still_safe_follow(self):
        f=alignment.VisibleAlignmentExecutorTest()
        f.setUp()
        ordinary=alignment.route_for(10.,cap=100,distance=.8,action="straight",owner=(1,1,1),ready=10.)
        f.state.route=ordinary
        f.ctl.history.append((10.,0.,0.,True))
        f.ctl.tick()
        action=f.ctl.execution
        f.clock.advance(.051)
        f.ctl.history.append((f.clock(),0.,0.,True))
        f.observe(.32)
        source=f.state.route
        f.state.route=replace(source,plan=replace(source.plan,valid_until=f.clock()+.09))
        f.ctl.tick()
        self.assertIs(f.ctl.execution,action)
        self.assertFalse(f.motor.commands[-1].stop)
        self.assertEqual(f.motor.commands[-1].capture_id,100)
        f.state.active_route_interlock=lambda _: "loss_search_ended"
        f.clock.advance(.051)
        f.ctl.history.append((f.clock(),0.,0.,True))
        f.ctl.tick()
        self.assertTrue(f.motor.commands[-1].stop)


if __name__=="__main__":
    unittest.main()