"""A real SensorHub and Navigation gate through both motor-register checks."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_attue_known_partial_recovery as recovery
import test_fast_control_handoff2124 as fixtures
from attue.live_alignment import ALIGN_ACTION
from attue.pair_withdrawal import GuardedPairWithdrawal, guarded_motion_check, recover_guarded_partial


@unittest.skipUnless((fixtures.LEGACY/'continuous_follow/navigation_runtime.py').is_file(),
                     'uses the board wheel model without opening a device')
class AlignmentRegisterHandoffTest(unittest.TestCase):
    def fixture(self):
        f = fixtures.FastControlHandoffTest()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.nav.visible_alignment = True
        f.frontend.on_ready = f.nav._observations_ready
        f.nav._publish(None, 'localization_restarting')
        f.clock.advance()
        f.ctl.feedback()
        f.offer(box=(.71,.18,.87,.84), publish_range=False)
        route, reason = f.nav.execution_read(f.clock())
        self.assertIsNone(reason)
        self.assertEqual(route.plan.action, ALIGN_ACTION)

        accepted = []
        def guard(intent, *, pair_start=False):
            f.ctl.guard(intent, pair_start=pair_start)
            accepted.append('right' if pair_start else 'left')
        f.motor.guard = guard
        return f, accepted

    def update_rgb(self, f, box):
        f.clock.advance()
        f.offer(box=box, raw=False, publish_range=False)

    def wire_fixture(self):
        f, _ = self.fixture()
        wire = recovery.fixture()
        wire.wire.clock = f.clock
        f.clock.wait = lambda seconds: setattr(f.clock, 'now', f.clock.now+seconds)
        f.ctl.motor = wire.motor
        f.ctl.cancel_error = recovery.MotionWriteCancelled
        wire.motor.motion_guard = lambda intent: guarded_motion_check(f.ctl, intent)
        wire.motor.motion_pair_guard = lambda intent: guarded_motion_check(f.ctl, intent, pair_start=True)
        return f, wire

    def test_new_same_side_true_rgb_does_not_block_the_left_write(self):
        f, accepted = self.fixture()
        old_bearing = f.nav.alignment_bearing(f.clock())

        def on_right_write():
            self.update_rgb(f, (.67,.18,.83,.84))
            latest = f.nav.alignment_bearing(f.clock())
            self.assertGreater(latest.exposure_s, old_bearing.exposure_s)
            self.assertGreater(latest.error_ratio, .12)
            self.assertIsNone(f.nav.alignment_bearing_interlock(f.clock(), latest))
            self.assertEqual(f.nav.alignment_bearing_interlock(f.clock(), old_bearing),
                             'alignment_bearing_superseded')

        f.motor.between_registers = on_right_write
        f.ctl.tick()
        self.assertEqual(accepted, ['right','left'])
        self.assertEqual(f.motor.confirmed_pair, (1,-1))
        self.assertFalse(f.motor.commands[-1].stop)

    def test_centered_or_opposite_real_rgb_cannot_finish_the_old_pair(self):
        for box in ((.42,.18,.58,.84),(.12,.18,.30,.84)):
            with self.subTest(box=box):
                f, accepted = self.fixture()
                f.motor.between_registers = lambda: self.update_rgb(f, box)
                with self.assertRaisesRegex(RuntimeError, 'new_action_revoked_pair'):
                    f.ctl.tick()
                self.assertEqual(accepted, ['right'])
                self.assertFalse(f.motor.commands)

    def test_new_ir_blocks_left_and_fences_existing_visible_bearing(self):
        f, accepted = self.fixture()
        bearing = f.nav.alignment_bearing(f.clock())

        def on_right_write():
            f.clock.advance()
            f.hub.infrared('front_ir', f.clock())
            self.assertEqual(f.nav.alignment_bearing_interlock(f.clock(), bearing), 'front_ir')

        f.motor.between_registers = on_right_write
        with self.assertRaisesRegex(RuntimeError, 'front_ir'):
            f.ctl.tick()
        self.assertEqual(accepted, ['right'])
        self.assertFalse(f.motor.commands)
        f.clock.advance()
        f.hub.infrared(None, f.clock())
        self.assertIsNone(f.nav.alignment_bearing(f.clock()))
        f.ctl.feedback()
        f.offer(box=(.71,.18,.87,.84), publish_range=False)
        self.assertGreater(f.nav.alignment_bearing(f.clock()).exposure_s, bearing.exposure_s)

    def test_gesture_pause_has_priority_over_a_localization_wait(self):
        f, accepted = self.fixture()
        prior = f.nav.alignment_bearing(f.clock())

        def on_right_write():
            f.clock.advance()
            f.hub.operator('gesture_paused')
            reason = f.nav.alignment_bearing_interlock(f.clock(), prior)
            self.assertEqual(reason, 'gesture_paused')

        f.motor.between_registers = on_right_write
        with self.assertRaisesRegex(RuntimeError, 'gesture_paused'):
            f.ctl.tick()
        self.assertEqual(accepted, ['right'])
        self.assertFalse(f.motor.commands)

    def test_centered_rgb_after_right_ack_rolls_back_and_fresh_target_rearms(self):
        f, case = self.wire_fixture()
        right_request = ('speed','right',1)
        original = case.wire.write
        first = True

        def center_after_right_request(key, body):
            nonlocal first
            original(key, body)
            if first and key == right_request:
                first = False
                self.assertEqual(case.wire.last_transaction['stage'], 'complete')
                f.offer(box=(.42,.18,.58,.84), raw=False, publish_range=False)

        case.wire.write = center_after_right_request
        with patch('time.monotonic', f.clock):
            with self.assertRaises(GuardedPairWithdrawal) as caught:
                f.ctl.tick()
            withdrawal = caught.exception
            self.assertTrue(withdrawal.partial)
            self.assertEqual(withdrawal.reason, 'new_action_revoked_pair')
            self.assertEqual(withdrawal.right_ack_sequence, case.wire.recent_wire[0]['seq'])
            self.assertEqual(case.wire.operations, [right_request, ('speed','right',0),
                ('speed','left',0), ('stop','right',1), ('stop','left',1)])
            sensors = SimpleNamespace(hub=f.hub)
            self.assertTrue(recover_guarded_partial(f.ctl, withdrawal, sensors, f.ctl.stop,
                                                    f.log, f.clock))
            barrier = f.ctl.not_before
            self.assertEqual(barrier, f.clock())
            self.assertEqual(f.ctl.last_pair, (0,0))
            self.assertIsNone(case.motor.backend.motion_write_fault)
            self.assertEqual(case.wire.operations[5:], [('verify',8,20), ('verify',0,3), ('verify',8,20)])
            self.assertEqual([(l,r) for _,l,r,_ in f.ctl.history],[(0,0),(0,0)])
            f.ctl.tick()
            self.assertEqual(len(case.wire.operations),8)

            f.clock.advance()
            row = dict(timestamp=f.clock(),left_rpm=0,right_rpm=0)
            f.ctl.history.append((f.clock(),0,0,True))
            f.nav.feedback(row)
            f.offer(box=(.71,.18,.87,.84), publish_range=False)
            route, reason = f.nav.execution_read(f.clock())
            self.assertIsNone(reason)
            self.assertGreater(min(route.plan.map_stamp,route.plan.target_stamp),barrier)
            f.ctl.tick()
            self.assertEqual(f.ctl.last_pair, (1,-1))
            self.assertEqual(case.wire.operations[-2:], [right_request, ('speed','left',1)])

    def test_unknown_wire_timeout_while_aligning_stays_terminal(self):
        for side in ('right','left'):
            with self.subTest(side=side):
                f, case = self.wire_fixture()
                case.wire.timeout_on = ('speed',side,1)
                with patch('time.monotonic', f.clock), self.assertRaises(TimeoutError):
                    f.ctl.tick()
                self.assertIn(case.wire.timeout_on,case.wire.operations)
                self.assertTrue(case.wire.rx_uncertain)
                self.assertIsNotNone(case.motor.backend.motion_write_fault)
                self.assertNotIn(('verify',8,20),case.wire.operations)
