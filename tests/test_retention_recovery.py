"""Unknown-space recovery does not perpetuate a prior unlocalized veto."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from attue.evidence_retention import ContactRetention
from attue.latest_raw import PreparedGrid, validate_execution_view
from attue.live_mapping import ORIGIN
from attue.perception import GRID_SHAPE, RESOLUTION
import test_action_execution as action_fixtures


class RetentionRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.retention=ContactRetention()
        self.model=action_fixtures.Model()

    def packet(self,stamp,*,contact=None,one_clear=False):
        grid=np.full(GRID_SHAPE,-1,np.int8)
        if contact is not None:
            grid[contact]=1
        if one_clear:
            grid[0,0]=0
        return SimpleNamespace(camera_generation=1,depth_exposure_s=stamp,
            color_exposure_s=stamp,color_device_us=round(stamp*1e6),
            depth_device_us=round(stamp*1e6),cap=round(stamp*100),
            prepared_layers=(grid,grid.copy(),np.zeros(GRID_SHAPE,bool),np.empty((0,3))))

    def route(self,stamp):
        factory=action_fixtures.ActionExecutionTest()
        factory.setUp()
        route=factory.route(stamp=stamp)
        grid=np.zeros(GRID_SHAPE,np.int8)
        return replace(route,cells=grid,observation=SimpleNamespace(camera_generation=1,
            grid=grid,origin=ORIGIN,resolution=RESOLUTION))

    def ready(self,packet,wheels):
        occupied,unresolved=self.retention.update(packet,wheels,self.model)
        return PreparedGrid(packet,occupied=occupied,unresolved_contact=unresolved,
            unresolved_contact_at=self.retention.unresolved_contact_at)

    def wheels(self,start,end):
        return tuple((round(t,8),0.,0.,True) for t in np.arange(start,end+.00001,.05))

    def test_older_unlocalized_view_cannot_globally_veto_explicit_new_route(self):
        # This snapshot is genuinely older than the new route; no elapsed-time
        # threshold or invented all-clear observation is involved.
        ready=PreparedGrid(self.packet(10.4,one_clear=True),unresolved_contact=True)
        route=self.route(10.5)
        self.assertIsNone(validate_execution_view(route,ready,(),self.model,10.5,(4,4)))

    def test_feedback_gap_without_any_actual_contact_is_not_a_hazard(self):
        self.retention.update(self.packet(10.),((10.,0.,0.,True),),self.model)
        _,unresolved=self.retention.update(self.packet(10.4,one_clear=True),
                                           ((10.4,0.,0.,True),),self.model)
        self.assertFalse(unresolved)

    def test_unknown_frames_do_not_retime_unlocalized_contact_event(self):
        self.ready(self.packet(10.,contact=(120,80)),self.wheels(10.,10.))
        broken=((10.,0.,0.,True),(10.4,0.,0.,True))
        ready=self.ready(self.packet(10.4,one_clear=True),broken)
        self.assertTrue(ready.unresolved_contact)
        self.assertEqual(ready.unresolved_contact_at,10.4)
        for stamp in (10.5,10.6):
            ready=self.ready(self.packet(stamp,one_clear=True),self.wheels(10.4,stamp))
            self.assertTrue(ready.unresolved_contact)
            self.assertEqual(ready.unresolved_contact_at,10.4)
        self.assertEqual(validate_execution_view(self.route(10.),ready,
            self.wheels(10.4,10.6),self.model,10.6,(4,4)),
            'measured_contact_alignment_unavailable')
        self.assertIsNone(validate_execution_view(self.route(10.5),ready,
            self.wheels(10.4,10.6),self.model,10.6,(4,4)))

    def test_repeated_disjoint_wall_after_real_gap_does_not_refresh_global_veto(self):
        self.ready(self.packet(10.,contact=(120,80)),self.wheels(10.,10.))
        self.ready(self.packet(10.4,contact=(120,80)),
                   ((10.,0.,0.,True),(10.4,0.,0.,True)))
        for stamp in (10.5,10.6,10.7):
            ready=self.ready(self.packet(stamp,contact=(120,80),one_clear=True),
                             self.wheels(10.4,stamp))
            self.assertEqual(ready.unresolved_contact_at,10.4)
            self.assertTrue(ready.occupied[120,80])
            self.assertIsNone(validate_execution_view(self.route(stamp-.05),ready,
                self.wheels(10.4,stamp),self.model,stamp,(4,4)))
        # A genuinely measured point near the body remains a spatial veto even
        # for a new explicit plan, independently of the older event boundary.
        ready=self.ready(self.packet(10.8,contact=(80,32),one_clear=True),
                         self.wheels(10.4,10.8))
        self.assertEqual(validate_execution_view(self.route(10.75),ready,
            self.wheels(10.4,10.8),self.model,10.8,(4,4)),'measured_contact')

    def test_fresh_local_contact_survives_holes_after_irrecoverable_history_cut(self):
        self.ready(self.packet(10.,contact=(120,80)),self.wheels(10.,10.))
        ready=self.ready(self.packet(10.4,contact=(80,32)),
                         ((10.,0.,0.,True),(10.4,0.,0.,True)))
        self.assertTrue(ready.occupied[80,32])
        ready=self.ready(self.packet(10.5,one_clear=True),self.wheels(10.4,10.5))
        self.assertTrue(ready.occupied[80,32])
        self.assertEqual(ready.unresolved_contact_at,10.4)
        self.assertEqual(self.retention.alignment_diagnostic(),
                         ("pre_reference_contact_quarantined",10.4,10.4,10.4,0))
        self.assertEqual(validate_execution_view(self.route(10.45),ready,
            self.wheels(10.4,10.5),self.model,10.5,(4,4)),'measured_contact')

    def test_real_insufficient_alignment_is_distinct_from_an_old_cut(self):
        self.ready(self.packet(10.,contact=(120,80)),self.wheels(10.,10.))
        ready=self.ready(self.packet(10.2,one_clear=True),self.wheels(10.,10.))
        self.assertTrue(ready.unresolved_contact)
        self.assertEqual(self.retention.alignment_diagnostic(),("awaiting_alignment",10.2,None,10.,1))
        ready=self.ready(self.packet(10.25,one_clear=True),self.wheels(10.,10.25))
        self.assertFalse(ready.unresolved_contact)
        self.assertEqual(self.retention.alignment_diagnostic()[0],"no_unresolved_contact")

    def test_cancelled_old_action_cannot_revive_but_fresh_disjoint_route_can_move(self):
        f=action_fixtures.ActionExecutionTest()
        f.setUp()
        ready=[None]
        f.state.validate_execution=lambda route,now,pair,wheels,**kw: validate_execution_view(
            route,ready[0],wheels,self.model,now,pair,**kw)
        f.state.candidate=self.route(10.)
        f.ctl.tick()
        self.assertTrue(any(f.ctl.last_pair))
        self.ready(self.packet(10.,contact=(120,80)),self.wheels(10.,10.))
        f.clock.now=10.4
        f.ctl.history.append((10.4,0.,0.,True))
        ready[0]=self.ready(self.packet(10.4,one_clear=True),
                            ((10.,0.,0.,True),(10.4,0.,0.,True)))
        f.ctl.tick()
        self.assertEqual(f.ctl.last_pair,(0,0))
        self.assertIsNone(f.ctl.execution)
        # Operator pause/resume does not re-admit the rejected old candidate.
        f.state.hard='gesture_paused'
        f.tick(feedback=(0,0))
        f.state.hard=None
        f.tick(feedback=(0,0))
        self.assertEqual(f.ctl.last_pair,(0,0))
        self.assertIsNone(f.ctl.execution)
        f.clock.now=10.55
        f.ctl.history.append((10.55,0.,0.,True))
        ready[0]=self.ready(self.packet(10.55,contact=(120,80),one_clear=True),
                            self.wheels(10.4,10.55))
        f.state.candidate=replace(self.route(10.55),plan=replace(self.route(10.55).plan,cap=2))
        f.ctl.tick()
        self.assertTrue(any(f.ctl.last_pair))
        self.assertEqual(f.ctl.execution.route.plan.map_stamp,10.55)


if __name__=='__main__':
    unittest.main()
