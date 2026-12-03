"""Timing from the 12:07:09 field run, with synthetic geometry and no devices."""
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from attue.latest_raw import PreparedGrid
from attue.live_alignment import ALIGN_ACTION, build_alignment
from attue.live_sensor import VisibleBearing
from test_perception import H, W, binding
import test_attue_known_partial_recovery as wire_fixture
import test_action_publication as publication
import test_fast_control_handoff2124 as handoff
import test_retention_recovery as retention


RUN = Path(__file__).resolve().parents[1]/'runs/run_20261127_120709_7d2de4d8/events.jsonl'
CONTACT_WAIT = 'measured_contact_alignment_unavailable'


@lru_cache(maxsize=1)
def recording():
    events = defaultdict(list)
    with RUN.open(encoding='utf8') as stream:
        for row in map(json.loads,stream):
            events[row['event']].append(row)
    return events


@unittest.skipUnless(RUN.is_file(),'requires the 2026-11-27 12:07:09 field log')
class RecordedRecoveryTest(unittest.TestCase):
    def test_cap879_waits_for_a_possible_bracket_then_abandons_the_proven_gap(self):
        events = recording()
        contact = next(r for r in events['attue_contact_alignment'] if r['cap']==879)
        stamp, reference = contact['depth_exposure'], contact['reference_at']
        before = max(r['sampled_at'] for r in events['attue_feedback'] if r['sampled_at']<stamp)
        after = min(r['sampled_at'] for r in events['attue_feedback'] if r['sampled_at']>stamp)
        self.assertGreater(after-before,.3)
        self.assertGreater(stamp-before,.15)
        f = retention.RetentionRecoveryTest()
        f.setUp()
        def rows(cutoff):
            samples = events['attue_feedback']+events['attue_guarded_partial_stop_feedback']
            return tuple(sorted((r['sampled_at'],r['left_rpm'],r['right_rpm'],True)
                                for r in samples if reference-.6<=r['sampled_at']<=cutoff))
        f.ready(f.packet(reference,contact=(120,80)),rows(reference))
        f.ready(f.packet(stamp,contact=(120,80)),rows(before))
        self.assertEqual(f.retention.alignment_diagnostic()[0],'awaiting_alignment')
        f.ready(f.packet(stamp+.01,contact=(120,80)),rows(after))
        # A newer depth source still inside the gap cannot become the reference.
        self.assertEqual(f.retention.alignment_diagnostic()[0],'awaiting_alignment')
        all_clear = f.packet(stamp+.02)
        for layer in all_clear.prepared_layers[:2]:
            layer.fill(0)
        f.ready(all_clear,rows(after))
        self.assertEqual(f.retention.alignment_diagnostic()[0],'awaiting_alignment')
        new_depth = after+.02
        ready = f.ready(f.packet(new_depth,contact=(80,32)),rows(after))
        self.assertEqual(f.retention.alignment_diagnostic(),
                         ('pre_reference_contact_quarantined',stamp,stamp,new_depth,0))
        self.assertEqual(ready.unresolved_contact_at,stamp)
        self.assertTrue(ready.occupied[80,32])

    def test_repeated_polls_retain_original_contact_event_not_tick_597(self):
        events = recording()
        contact = next(r for r in events['attue_contact_alignment'] if r['cap']==879)
        polls = [r['t'] for r in events['attue_tick'] if r['sequence'] in (595,596,597)]
        self.assertEqual(len(polls),3)
        f = publication.ActionPublicationTest()
        f.setUp()
        raster = retention.RetentionRecoveryTest()
        packet = raster.packet(contact['depth_exposure'],one_clear=True)
        f.nav.frontend = SimpleNamespace(peek_control=lambda:(PreparedGrid(packet,
            unresolved_contact=True,unresolved_contact_at=contact['event_at']),()))
        # Use the real navigation floor reader and executor. The prerecorded
        # arbitration result is not reconstructed from missing depth buffers.
        f.nav.execution_read_for_write = lambda *args, **kw: (None,CONTACT_WAIT)
        for stamp in polls:
            f.clock.now = stamp
            f.ctl.tick()
        self.assertEqual(f.ctl.not_before,contact['event_at'])
        self.assertEqual(f.ctl.last_pair,(0,0))


class RecoverySafetyTest(unittest.TestCase):
    def test_unstamped_wait_holds_its_first_boundary_then_requires_new_source(self):
        f = publication.ActionPublicationTest()
        f.setUp()
        real_read = f.nav.execution_read_for_write
        f.nav.execution_read_for_write = lambda *args, **kw: (None,CONTACT_WAIT)
        for stamp in (10.02,10.08,10.13):
            f.until(stamp)
            f.ctl.tick()
        self.assertEqual(f.ctl.not_before,10.02)
        self.assertFalse(f.motor.registers)
        f.nav.execution_read_for_write = real_read
        f.nav._publish(f.route)
        f.ctl.tick()
        self.assertFalse(f.motor.registers)
        fresh = replace(f.route.plan,cap=2,distance_m=.5,map_stamp=10.05,
                        target_stamp=10.05,valid_until=10.30)
        f.nav._publish(replace(f.route,plan=fresh))
        f.until(10.16)
        f.ctl.tick()
        self.assertGreater(min(f.ctl.last_pair),0)
        f.until(10.19)
        f.hub.infrared('front_ir',10.19)
        f.ctl.tick()
        self.assertEqual(f.ctl.not_before,10.19)
        self.assertEqual(f.ctl.last_pair,(0,0))

    def test_quarantine_is_not_clearance_and_does_not_require_a_world_pose(self):
        f = retention.RetentionRecoveryTest()
        f.setUp()
        f.ready(f.packet(10.,contact=(120,80)),f.wheels(10.,10.))
        wheels = ((10.,0.,0.,True),(10.4,0.,0.,True),(10.45,0.,0.,True))
        f.ready(f.packet(10.4,one_clear=True),wheels)
        packet = f.packet(10.45,one_clear=True)
        packet.binding = binding()
        packet.depth_mm = np.full((H,W),2000,np.uint16)
        bearing = VisibleBearing(1045,1,(7,1,2),10.45,10.45,.26)
        for case, reason in (('depth_outage','no_current_depth_evidence'),
                             ('contact','measured_contact'),('holes',None),('clear',None)):
            with self.subTest(case=case):
                grid = np.full_like(packet.prepared_layers[0],-1 if case in ('depth_outage','holes') else 0)
                if case=='contact':
                    grid[80,32] = 1
                elif case=='holes':
                    grid[0,0] = 0
                snapshot = SimpleNamespace(**vars(packet))
                snapshot.prepared_layers = (grid,grid.copy(),*packet.prepared_layers[2:])
                ready = PreparedGrid(snapshot,unresolved_contact=True,
                                     unresolved_contact_at=10.4,contact_reference_at=10.4)
                candidate, verdict = build_alignment(ready,bearing,wheels,f.model,10.45)
                self.assertEqual(verdict,reason)
                if reason is not None:
                    self.assertIsNone(candidate)
                else:
                    self.assertEqual(candidate.route.plan.action,ALIGN_ACTION)
                    self.assertEqual(candidate.route.plan.distance_m,0.)
                    self.assertEqual(candidate.route.plan.map_stamp,10.45)

    def test_new_ir_episode_has_its_own_boundary_even_without_an_intermediate_tick(self):
        f = publication.ActionPublicationTest()
        f.setUp()
        f.nav._publish(f.route)
        for stamp in (10.02,10.07,10.12):
            f.clock.now = stamp
            f.hub.infrared('front_ir',stamp)
            f.ctl.tick()
            self.assertEqual(f.ctl.not_before,10.02)
            self.assertEqual(f.ctl.last_pair,(0,0))
        f.clock.now = 10.14
        f.hub.infrared(None,10.14)
        f.clock.now = 10.16
        f.hub.infrared('front_ir',10.16)
        f.ctl.tick()
        self.assertEqual(f.ctl.not_before,10.16)
        self.assertFalse(f.motor.registers)

    def test_later_repairable_wait_preserves_the_quarantine_and_releases_its_own_event(self):
        f = retention.RetentionRecoveryTest()
        f.setUp()
        f.ready(f.packet(10.,contact=(120,80)),f.wheels(10.,10.))
        f.ready(f.packet(10.4,one_clear=True),((10.,0.,0.,True),(10.4,0.,0.,True)))
        f.ready(f.packet(10.6,contact=(120,80)),f.wheels(10.4,10.4))
        self.assertEqual(f.retention.alignment_diagnostic()[0],'awaiting_alignment')
        self.assertEqual(f.retention.quarantine_reference(),10.4)
        f.ready(f.packet(10.65,one_clear=True),f.wheels(10.4,10.65))
        self.assertEqual(f.retention.alignment_diagnostic(),
                         ('pre_reference_contact_quarantined',10.4,10.4,10.4,0))


@unittest.skipUnless((handoff.LEGACY/'continuous_follow/navigation_runtime.py').is_file(),
                     'requires the pinned protocol model with no hardware')
class IndependentAlignmentRecoveryTest(unittest.TestCase):
    def fixture(self):
        f = handoff.FastControlHandoffTest()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.nav.visible_alignment = True
        f.frontend.on_ready = f.nav._observations_ready
        f.nav._publish(None,'localization_restarting')
        far_contact = f.grid.copy()
        far_contact[120,80] = 1
        far_contact[73,32] = -1
        f.clock.advance()
        f.ctl.feedback()
        f.offer(cells=far_contact,box=(.71,.18,.87,.84),publish_range=False)
        f.clock.now = 10.40
        f.ctl.feedback()
        f.offer(cells=far_contact,box=(.71,.18,.87,.84),publish_range=False)
        ready,_ = f.frontend.peek_control()
        self.assertEqual(ready.contact_reference_at,10.4)
        self.assertEqual(f.nav._ordinary_execution_read(f.clock()),(None,'localization_restarting'))
        wire = wire_fixture.fixture()
        wire.wire.clock = f.clock
        f.clock.wait = lambda seconds: setattr(f.clock,'now',f.clock.now+seconds)
        f.ctl.motor = wire.motor
        f.ctl.cancel_error = wire_fixture.MotionWriteCancelled
        wire.motor.motion_guard = lambda intent: wire_fixture.guarded_motion_check(f.ctl,intent)
        wire.motor.motion_pair_guard = lambda intent: wire_fixture.guarded_motion_check(f.ctl,intent,pair_start=True)
        return f,wire

    def publish_no_depth(self, f, *, advance=True):
        if advance:
            f.clock.advance()
        f.offer(cells=np.full_like(f.grid,-1),box=(.71,.18,.87,.84),publish_range=False)

    def test_fresh_body_turn_gets_two_wire_acks_during_reset_then_depth_outage_stops_it(self):
        f,wire = self.fixture()
        with patch('time.monotonic',f.clock):
            f.ctl.tick()
            self.assertEqual(f.ctl.last_pair,(1,-1))
            self.assertEqual(wire.wire.operations,[('speed','right',1),('speed','left',1)])
            receipt = wire.motor._last_write_receipt
            self.assertTrue(receipt['acknowledged'] and receipt['dispatched'])
            old_route = f.ctl.execution.route
            self.publish_no_depth(f)
            history = tuple(f.ctl.history)+((f.clock(),0.,0.,True),)
            self.assertEqual(f.nav.validate_execution(old_route,f.clock(),(1,-1),history,
                              deceleration_rpm_s=120.),'no_current_depth_evidence')
            f.ctl.history.append(history[-1])
            f.nav.feedback(dict(timestamp=f.clock(),left_rpm=0.,right_rpm=0.))
            f.ctl.tick()
            self.assertEqual(f.ctl.last_pair,(0,0))
            self.assertEqual(wire.wire.operations[-2:],[('stop','right',1),('stop','left',1)])

    def test_depth_outage_between_registers_uses_verified_rollback_not_a_second_speed(self):
        f,wire = self.fixture()
        write = wire.wire.write
        def after_right(register,body):
            write(register,body)
            if register==('speed','right',1):
                f.clock.now+=.015
                self.publish_no_depth(f,advance=False)
        wire.wire.write=after_right
        with patch('time.monotonic',f.clock):
            with self.assertRaises(wire_fixture.GuardedPairWithdrawal) as caught:
                f.ctl.tick()
            self.assertTrue(caught.exception.partial)
            self.assertEqual(caught.exception.reason,'new_action_revoked_pair')
            self.assertEqual(caught.exception.detail,'alignment_depth_stale')
            self.assertEqual(wire.wire.operations,[('speed','right',1),('speed','right',0),
                ('speed','left',0),('stop','right',1),('stop','left',1)])
            self.assertTrue(wire_fixture.recover_guarded_partial(f.ctl,caught.exception,
                SimpleNamespace(hub=f.hub),f.ctl.stop,f.log,f.clock))
            self.assertEqual(f.ctl.last_pair,(0,0))
