"""Rollback history is not a new action grant; do not recreate the CAP417 gap."""
from collections import defaultdict
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from attue.evidence_retention import historical_motion
from attue.latest_raw import PreparedGrid
from attue.live_mapping import ORIGIN
from attue.perception import GRID_SHAPE, RESOLUTION
from attue.swept_geometry import first_contact
import test_alignment_register_handoff_213135 as alignment
import test_attue_known_partial_recovery as wire_fixture
import test_fast_control_handoff2124 as handoff
import test_retention_recovery as retention


RUN=Path(__file__).resolve().parents[1]/'runs/run_20261127_182739_335f597e/events.jsonl'


class PartialStopContinuityTest(unittest.TestCase):
    def test_verified_nonzero_status_reaches_contact_history_but_not_action_history(self):
        f=alignment.AlignmentRegisterHandoffTest()
        self.addCleanup(f.doCleanups)
        case,wire=f.wire_fixture()
        wire.wire.feedback.extendleft(reversed([(None,0.,1.),(None,0.,1.)]))
        calls=[]
        last=wire.wire.read_stop_verification
        def observe(*args):
            calls.append(case.hub.execution_wheel_history())
            return last(*args)
        wire.wire.read_stop_verification=observe
        write=wire.wire.write
        def centered_after_right(op,body):
            write(op,body)
            if op==('speed','right',1):
                case.offer(box=(.42,.18,.58,.84),raw=False,publish_range=False)
        wire.wire.write=centered_after_right
        original=case.hub.execution_wheel_history()
        route,_=case.nav.execution_read(case.clock())
        with patch('time.monotonic',case.clock):
            with self.assertRaises(wire_fixture.GuardedPairWithdrawal) as caught:
                case.ctl.tick()
            self.assertTrue(wire_fixture.recover_guarded_partial(case.ctl,caught.exception,
                SimpleNamespace(hub=case.hub),case.ctl.stop,case.log,case.clock))
        self.assertTrue(calls and all(rows==original for rows in calls))
        rows=case.hub.execution_wheel_history()[len(original):]
        self.assertEqual([r[1:] for r in rows],[(0.,1.,True),(0.,1.,True),(0.,0.,True),(0.,0.,True)])
        self.assertEqual(tuple(case.ctl.history),rows[-2:])
        self.assertEqual(tuple(case.nav.control_wheels)[-2:],rows[-2:])
        self.assertFalse(any(r[2] for r in tuple(case.nav.control_wheels)[len(original):]))
        self.assertFalse(case.ctl._fresh_candidate(route,case.clock()))
        self.assertIsNone(wire.motor.backend.motion_write_fault)
        proof=next(r for name,r in case.log.rows if name=='attue_guarded_partial_recovery'
                   and r['phase']=='standstill_verified')
        self.assertEqual(proof['retained_coast_samples'],2)

        # The mapper still has no new world-frame result. A new, locally
        # checked turning prefix can resume, but the interrupted route cannot.
        self.assertEqual(case.nav._ordinary_execution_read(case.clock()),(None,'localization_restarting'))
        stopped=case.ctl.not_before
        case.ctl.tick()  # Observe the centered target with verified zero speed.
        case.clock.advance()
        row=dict(timestamp=case.clock(),left_rpm=0.,right_rpm=0.)
        case.ctl.history.append((case.clock(),0.,0.,True))
        case.nav.feedback(row)
        grid=case.grid.copy()
        grid[:40,:20]=-1  # Unknown outside this action's braking envelope.
        case.offer(cells=grid,box=(.71,.18,.87,.84),publish_range=False)
        wire.wire.write=write
        with patch('time.monotonic',case.clock):
            case.ctl.tick()
        self.assertEqual(wire.wire.operations[-2:],[('speed','right',1),('speed','left',1)])
        self.assertTrue(wire.motor._last_write_receipt['acknowledged'])
        self.assertTrue(wire.motor._last_write_receipt['dispatched'])
        self.assertLess(case.clock()-stopped,1.)
        self.assertTrue((grid[:40,:20]==-1).all())

    def test_failed_verification_does_not_publish_history(self):
        f=alignment.AlignmentRegisterHandoffTest()
        self.addCleanup(f.doCleanups)
        case,wire=f.wire_fixture()
        original=case.hub.execution_wheel_history()
        write=wire.wire.write
        def centered_after_right(op,body):
            write(op,body)
            if op==('speed','right',1):
                case.offer(box=(.42,.18,.58,.84),raw=False,publish_range=False)
        wire.wire.write=centered_after_right
        read=wire.wire.read_stop_verification
        def bad_status(*args):
            result=read(*args)
            if len(result)==20 and args[1]==8:
                result[1]=3  # No longer matches the verified RTU bytes.
            return result
        wire.wire.read_stop_verification=bad_status
        with patch('time.monotonic',case.clock):
            with self.assertRaises(wire_fixture.GuardedPairWithdrawal) as caught:
                case.ctl.tick()
            with self.assertRaisesRegex(RuntimeError,'fresh stop verification'):
                wire_fixture.recover_guarded_partial(case.ctl,caught.exception,
                    SimpleNamespace(hub=case.hub),case.ctl.stop,case.log,case.clock)
        self.assertEqual(case.hub.execution_wheel_history(),original)
        self.assertIsNotNone(wire.motor.backend.motion_write_fault)

    def test_forward_sweep_does_not_enter_a_rear_corner_by_touch_only(self):
        g=np.zeros(GRID_SHAPE,bool)
        g[73,6]=True  # CAP417 era: on the rear/right starting boundary only.
        def sweep(unknown):
            return first_contact(lambda r0,r1,c0,c1:g[r0:r1,c0:c1],g.shape,ORIGIN,
                                 RESOLUTION,(0.,0.,0.),.10,0.,.3,newly_swept=unknown)
        self.assertIsNone(sweep(True))
        self.assertEqual(sweep(False)[:2],(73,6))
        g[80,32]=True  # The forward sweep really enters this nose-side cell.
        self.assertEqual(sweep(True)[:2],(80,32))

    def test_pending_visual_work_does_not_insert_a_stop_with_current_local_support(self):
        case=handoff.FastControlHandoffTest()
        case.setUp()
        self.addCleanup(case.doCleanups)
        # Do not step the mapper or normal planner; only supply fresh local
        # depth/target observations and the usual wheel feedback.
        for _ in range(7):
            grid=case.grid.copy()
            grid[:40,:20]=-1
            self.assertGreater(min(case.tick(cells=grid)),0)
        self.assertTrue(all(not command.stop for command in case.motor.commands))
        self.assertTrue((grid[:40,:20]==-1).all())
        self.assertEqual(case.tick(infrared='front_ir'),(0,0))
        self.assertTrue(case.motor.commands[-1].stop)

    @unittest.skipUnless(RUN.is_file(),'requires the 18:27:39 recording')
    def test_cap417_and_cap420_have_real_support_when_verified_rows_are_not_discarded(self):
        rows=defaultdict(list)
        with RUN.open() as stream:
            for line in stream:
                row=json.loads(line)
                rows[row['event']].append(row)
        start=rows['attue_contact_alignment'][0]['reference_at']
        verified=rows['attue_partial_resume_floor'][0]['verified_at']
        recovery=rows['attue_guarded_partial_stop_feedback']
        f=retention.RetentionRecoveryTest()
        f.setUp()
        def samples(records):
            return [(r['sampled_at'],r['left_rpm'],r['right_rpm'],True) for r in records]
        for cut in rows['attue_contact_alignment'][1:3]:
            with self.subTest(cap=cut['cap']):
                self.assertGreater(cut['emitted_at'],verified)
                regular=[r for r in rows['attue_feedback'] if r['emitted_at']<=cut['emitted_at']]
                old=sorted(samples(regular+recovery[-2:]))
                full=sorted(samples(regular+recovery))
                with self.assertRaisesRegex(ValueError,'historical feedback gap'):
                    historical_motion(old,start,cut['depth_exposure'],f.model)
                historical_motion(full,start,cut['depth_exposure'],f.model)

        # Exercise the producer state, not just the integrator. Use synthetic
        # occupancy because these two exact depth rasters are not both saved.
        f.ready(f.packet(start,contact=(120,80)),samples([
            r for r in rows['attue_feedback'] if r['sampled_at']<=start]))
        for cut in rows['attue_contact_alignment'][1:3]:
            through=cut['emitted_at']
            frame=f.packet(cut['depth_exposure'],one_clear=True)
            regular=[r for r in rows['attue_feedback'] if r['emitted_at']<=through]
            occupied,unresolved=f.retention.update(frame,sorted(samples(regular+recovery)),f.model)
            self.assertFalse(unresolved)
            self.assertIsNone(f.retention.quarantine_reference())
            self.assertIsNone(PreparedGrid(frame,occupied=occupied).contact_reference_at)
