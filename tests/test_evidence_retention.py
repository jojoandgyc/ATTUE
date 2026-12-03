"""No-device contact-memory tests with explicit real-feedback input snapshots."""
from dataclasses import replace
import math
from types import SimpleNamespace
import unittest

import numpy as np

from attue.action_execution import ActionExecution
from attue.evidence_retention import ContactRetention, historical_motion
from attue.live_mapping import ORIGIN
from attue.perception import GRID_SHAPE, RESOLUTION


class Model:
    def motion(self, left, right):
        return ((left+right)/120., (right-left)/60.)


class ContactRetentionTest(unittest.TestCase):
    def setUp(self):
        self.model = Model()
        self.retention = ContactRetention()
        self.row = 80
        self.col = math.floor((1.45-ORIGIN[0])/RESOLUTION)

    def packet(self, stamp, *, contact=False, clear=False, generation=1):
        grid = np.full(GRID_SHAPE, 0 if clear else -1, np.int8)
        if contact:
            grid[self.row, self.col] = 1
        return SimpleNamespace(camera_generation=generation,depth_exposure_s=stamp,
            prepared_layers=(grid,grid.copy(),np.zeros(GRID_SHAPE,bool),np.empty((0,3))))

    def wheel(self, *stamps, speed=0.):
        return tuple((t,speed,speed,True) for t in stamps)

    def test_holes_retain_a_measured_hit_but_partial_observed_clear_releases_it(self):
        source = self.packet(10.,contact=True)
        occupied, unresolved = self.retention.update(source,self.wheel(10.),self.model)
        self.assertTrue(occupied[self.row,self.col])
        self.assertFalse(unresolved)
        unknown = self.packet(10.1)
        occupied, unresolved = self.retention.update(unknown,self.wheel(10.,10.1),self.model)
        self.assertTrue(occupied[self.row,self.col])
        self.assertFalse(unresolved)
        self.assertEqual(self.retention.sources[0].measured_at,10.)
        self.assertEqual(self.retention.sources[0].frame_stamp,10.)
        self.assertEqual(self.retention.sources[0].aligned_at,10.1)
        self.assertTrue((unknown.prepared_layers[0]==-1).all())
        clearer = self.packet(10.2)
        clearer.prepared_layers[0][self.row,self.col] = 0
        clearer.prepared_layers[1][self.row,self.col] = 0
        occupied, unresolved = self.retention.update(clearer,self.wheel(10.,10.1,10.2),self.model)
        self.assertFalse(occupied.any())
        self.assertFalse(unresolved)
        self.assertFalse(self.retention.sources)

    def test_actual_translation_moves_contacts_to_the_current_frame_without_new_source_time(self):
        self.retention.update(self.packet(10.,contact=True),self.wheel(10.,speed=60.),self.model)
        occupied, unresolved = self.retention.update(self.packet(10.2),
                                                    self.wheel(10.,10.2,speed=60.),self.model)
        self.assertFalse(unresolved)
        self.assertTrue(occupied[self.row,self.col-4])
        self.assertFalse(occupied[self.row,self.col])
        self.assertEqual(self.retention.sources[0].measured_at,10.)
        self.assertEqual(self.retention.sources[0].frame_stamp,10.)
        self.assertEqual(self.retention.sources[0].aligned_at,10.2)

    def test_real_rotation_uses_measured_direction_instead_of_command_assumptions(self):
        self.retention.update(self.packet(10.,contact=True),((10.,-30.,30.,True),),self.model)
        occupied, unresolved = self.retention.update(self.packet(10.1),
                        ((10.,-30.,30.,True),(10.1,-30.,30.,True)),self.model)
        self.assertFalse(unresolved)
        rr,cc=np.nonzero(occupied)
        self.assertTrue(len(rr))
        self.assertLess(float(rr.mean()),self.row)
        self.assertLessEqual(abs(float(cc.mean())-self.col),1.)

    def test_missing_samples_after_priming_preserve_an_unresolved_contact(self):
        self.retention.update(self.packet(10.,contact=True),self.wheel(10.),self.model)
        occupied, unresolved = self.retention.update(self.packet(10.4),self.wheel(10.,10.4),self.model)
        self.assertTrue(unresolved)
        self.assertFalse(occupied.any())
        self.assertTrue(self.retention.armed)
        # The real >300 ms feedback gap makes the old frame unplaceable. Its
        # action-revocation event survives, but those old coordinates cannot
        # masquerade as a currently aligned obstacle map.
        self.assertEqual(self.retention.unresolved_contact_at,10.4)
        self.assertEqual(self.retention._aligned_at,10.4)
        _, unresolved = self.retention.update(self.packet(10.5),self.wheel(10.4,10.5),self.model)
        self.assertTrue(unresolved)
        self.assertEqual(self.retention.unresolved_contact_at,10.4)
        self.assertEqual(self.retention._aligned_at,10.5)

    def test_later_available_real_history_can_align_and_release_an_unresolved_hit(self):
        self.retention.update(self.packet(10.,contact=True),self.wheel(10.),self.model)
        _, unresolved = self.retention.update(self.packet(10.2),self.wheel(10.),self.model)
        self.assertTrue(unresolved)
        clearer=self.packet(10.25)
        clearer.prepared_layers[0][self.row,self.col]=0
        clearer.prepared_layers[1][self.row,self.col]=0
        occupied, unresolved=self.retention.update(clearer,self.wheel(10.,10.1,10.25),self.model)
        self.assertFalse(unresolved)
        self.assertFalse(occupied.any())

    def test_pre_feedback_startup_never_primes_cross_frame_execution_history(self):
        first=self.packet(10.,contact=True)
        occupied, unresolved=self.retention.update(first,(),self.model)
        self.assertTrue(occupied[self.row,self.col])
        self.assertFalse(unresolved)
        self.assertFalse(self.retention.armed)
        self.assertFalse(self.retention.sources)
        self.retention.update(self.packet(10.05),(),self.model)
        self.assertFalse(self.retention.armed)
        # The original cold-start frame cannot admit an action from a later
        # first sample. This is the execution boundary, not inferred standstill.
        route=SimpleNamespace(observation=SimpleNamespace(camera_generation=1),
            plan=SimpleNamespace(epoch=(1,1),target_id=(1,2,3),cap=1,map_stamp=10.,
                target_stamp=10.,valid_until=10.25,action='straight',distance_m=.8,angle_rad=0.))
        with self.assertRaises(ValueError):
            ActionExecution.admit(1,route,10.1,self.wheel(10.1),self.model,.3,.3,.9)
        occupied, unresolved=self.retention.update(self.packet(10.1),self.wheel(10.1),self.model)
        self.assertTrue(self.retention.armed)
        self.assertFalse(occupied.any())
        self.assertFalse(unresolved)
        # After that boundary, even a fresh no-sample snapshot cannot disarm it.
        self.retention.update(self.packet(10.2,contact=True),self.wheel(10.1,10.2),self.model)
        _, unresolved=self.retention.update(self.packet(10.3),(),self.model)
        self.assertTrue(unresolved)
        self.assertTrue(self.retention.armed)

    def test_far_hit_is_retained_across_holes_in_the_whole_finite_grid(self):
        far=self.packet(10.)
        far.prepared_layers[0][80,80]=1
        occupied,_=self.retention.update(far,self.wheel(10.),self.model)
        self.assertTrue(occupied[80,80])
        occupied,unresolved=self.retention.update(self.packet(10.1),self.wheel(10.,10.1),self.model)
        self.assertTrue(occupied[80,80])
        self.assertFalse(unresolved)

    def test_generation_change_never_mixes_old_contact_coordinates(self):
        self.retention.update(self.packet(10.,contact=True),self.wheel(10.),self.model)
        occupied,unresolved=self.retention.update(self.packet(10.1,generation=2),self.wheel(10.1),self.model)
        self.assertFalse(occupied.any())
        self.assertFalse(unresolved)
        self.assertEqual(self.retention.generation,2)

    def test_arrays_are_owned_and_cannot_be_made_writable(self):
        source=self.packet(10.,contact=True)
        occupied,_=self.retention.update(source,self.wheel(10.),self.model)
        source.prepared_layers[0].fill(-1)
        self.assertTrue(occupied[self.row,self.col])
        with self.assertRaises(ValueError):
            occupied.setflags(write=True)
        with self.assertRaises(ValueError):
            self.retention.sources[0].occupied.setflags(write=True)

    def test_many_known_locations_do_not_become_an_unresolved_wheel_gap(self):
        history=[]
        for index in range(40):
            stamp=10.+index*.01
            packet=self.packet(stamp)
            packet.prepared_layers[0][70+index//10,30+index%10]=1
            history.append((stamp,0.,0.,True))
            occupied,unresolved=self.retention.update(packet,tuple(history),self.model)
            self.assertFalse(unresolved)
        self.assertEqual(int(occupied.sum()),40)

    def test_subcell_motion_does_not_inflate_a_retained_contact_on_every_frame(self):
        self.retention.update(self.packet(10.,contact=True),self.wheel(10.,speed=6.),self.model)
        for index in range(1,31):
            stamp=10.+index*.01
            previous=10.+(index-1)*.01
            occupied,unresolved=self.retention.update(self.packet(stamp),
                self.wheel(previous,stamp,speed=6.),self.model)
            self.assertFalse(unresolved)
        # Only 3 cm of measured movement. Query-cell conservative overlap may
        # occupy two cells, but resampling old output must not grow thirty cells.
        self.assertLessEqual(int(occupied.sum()),2)
        self.assertEqual(self.retention.sources[0].measured_at,10.)

    def test_original_cap402_history_bracket_resolves_without_relaxing_current_feedback(self):
        before=35856.495558186
        exposure=35856.649503511006
        after=35856.652987884
        start=35856.348894586
        initial=((35856.30,0.,0.,True),)
        self.retention.update(self.packet(start,contact=True),initial,self.model)
        _,unresolved=self.retention.update(self.packet(exposure),initial+((before,0.,0.,True),),self.model)
        self.assertTrue(unresolved)
        real_history=initial+((before,0.,0.,True),(after,0.,0.,True))
        occupied,unresolved=self.retention.update(self.packet(after+.01),real_history,self.model)
        self.assertFalse(unresolved)
        self.assertFalse(self.retention.unlocalized_overflow)
        self.assertTrue(occupied[self.row,self.col])
        self.assertTrue(any(source.measured_at==start for source in self.retention.sources))
        # The separate current-sample integrator still rejects the old end row.
        from attue.action_execution import motion_from_feedback
        with self.assertRaises(ValueError):
            motion_from_feedback(real_history,start,exposure,self.model)
        with self.assertRaises(ValueError):
            historical_motion(((10.,0.,0.,True),(10.4,0.,0.,True)),10.,10.39,self.model)

    def test_unlocalized_storage_is_bounded_and_does_not_silently_drop_the_fact(self):
        retention=ContactRetention(max_unaligned_sources=2)
        retention.update(self.packet(10.,contact=True),self.wheel(10.),self.model)
        for stamp in (10.4,10.8,11.2,11.6):
            _,unresolved=retention.update(self.packet(stamp,contact=True),(),self.model)
            self.assertTrue(unresolved)
            self.assertLessEqual(len(retention._pending),2)
        occupied,unresolved=retention.update(self.packet(11.7,clear=True),self.wheel(11.7),self.model)
        self.assertFalse(occupied.any())
        self.assertFalse(unresolved)
