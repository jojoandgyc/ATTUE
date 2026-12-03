"""A hole is not a hit; retained evidence must reach both planning and actuation."""
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from attue.latest_raw import PreparedGrid, evidence_for_packet, validate_execution_view
from attue.live_control import Route, local_sweep
from attue.live_mapping import ORIGIN
from attue.perception import RESOLUTION
from attue.route_handoff import _updated_view, refresh_route
import test_action_execution as execution
import test_fast_control_handoff2124 as handoff
import test_retention_recovery as retention

RUN=Path(os.environ.get('ATTUE_COLLISION_RUN',Path(__file__).resolve().parents[1]/'runs'/
                        'run_20261127_135353_0c0c412c'))


@unittest.skipUnless((RUN/'scenes'/'index.jsonl').is_file(),'requires the baseline field archive')
class RecordedCollisionTest(unittest.TestCase):
    def test_capture_chain_and_exact_archived_route_layers(self):
        with (RUN/'events.jsonl').open() as stream:
            events=[json.loads(row) for row in stream]
        writes={r['sequence']:r for r in events if r['event']=='attue_write'}
        self.assertEqual((writes[281]['left_rpm'],writes[281]['right_rpm']),(8,10))
        self.assertEqual((writes[282]['left_rpm'],writes[282]['right_rpm']),(0,0))
        self.assertTrue(all(writes[i]['receipt']['acknowledged'] for i in (281,282)))
        stops={r['cap']:r for r in events if r['event']=='attue_execution_finished'
               and r['reason']=='measured_contact' and r['cap'] in (452,480)}
        self.assertLess(writes[281]['receipt']['completed_at'],stops[452]['t'])
        self.assertLess(stops[452]['t'],writes[282]['receipt']['completed_at'])
        reject=next(r for r in events if r['event']=='attue_candidate_not_admitted' and r['cap']==485)
        self.assertEqual(reject['reason'],'source_not_admissible')
        self.assertAlmostEqual(reject['admission_floor'],stops[480]['t'],places=6)
        self.assertLess(min(reject['map_exposure'],reject['target_exposure']),reject['admission_floor'])
        # The exact route-exposure archives do not contain the live retained
        # mask. Only recheck what was recorded; never impute a live veto cell.
        with (RUN/'scenes'/'index.jsonl').open() as stream:
            scenes={row['cap']:row for row in map(json.loads,stream)}
        self.assertNotIn(452,scenes)
        for cap in (480,493,522,639,816,1357):
            with self.subTest(cap=cap):
                scene=scenes[cap]
                action=next(r for r in events if r['event']=='attue_execution_admitted' and r['cap']==cap)
                self.assertEqual((*action['epoch'],action['map_exposure']),
                                 (scene['camera_generation'],scene['epoch'],scene['depth_exposure_s']))
                with np.load(RUN/'scenes'/f"{scene['key']}-cells.npz") as layers:
                    grid=layers['current']
                    cells=layers['static'].copy()
                    cells[(grid==1)|layers['dynamic']]=1
                    view=SimpleNamespace(grid=grid,origin=scene['origin'],resolution=scene['resolution'])
                    self.assertIsNone(local_sweep(Route(None,view,cells),(0.,0.,0.),
                        action['distance_m'],action['angle_rad'],1.))


class CollisionHandoffTest(unittest.TestCase):
    def test_retained_hit_is_not_relabelled_as_a_measurement_from_the_new_frame(self):
        case=retention.RetentionRecoveryTest()
        case.setUp()
        packet=case.packet(10.1,one_clear=True)
        occupied=np.zeros_like(packet.prepared_layers[0],bool)
        occupied[80,32]=True
        ready=PreparedGrid(packet,occupied=occupied)
        reason=validate_execution_view(case.route(10.1),ready,((10.1,0.,0.,True),),
                                       case.model,10.1,(4,4))
        self.assertEqual(reason,'measured_contact')
        hit=json.loads(json.dumps(reason.witness))
        self.assertEqual((hit['layer'],hit['cell'],hit['view_cap']),('retained',[80,32],packet.cap))
        self.assertIsNone(hit['source_cap'])
        self.assertIsNone(hit['source_exposure'])
        self.assertEqual(hit['sweep'],'command_braking')
        r,c=np.array(hit['cell'])-hit['patch']['offset']
        self.assertEqual(hit['patch']['layers']['current'][r][c],-1)
        self.assertTrue(hit['patch']['layers']['occupied'][r][c])

    def test_actual_motion_hit_has_priority_over_command_hit(self):
        case=retention.RetentionRecoveryTest()
        case.setUp()
        packet=case.packet(10.1,contact=(80,32))
        wheels=((10.1,6.,6.,True),)
        reason=validate_execution_view(case.route(10.1),PreparedGrid(packet),wheels,
                                       case.model,10.1,(4,4))
        self.assertEqual(reason,'measured_contact')
        self.assertEqual(reason.witness['sweep'],'actual_braking')

    def test_unobserved_footprint_needs_no_map_painting_and_real_hits_remain(self):
        case=retention.RetentionRecoveryTest()
        case.setUp()
        current=case.packet(10.1,one_clear=True).prepared_layers[0]
        route=replace(case.route(10.1),cells=current,observation=SimpleNamespace(
            grid=current,origin=ORIGIN,resolution=RESOLUTION,camera_generation=1))
        self.assertIsNone(local_sweep(route,(0.,0.,0.),.04,0.,.15))
        self.assertEqual(current[80,32],-1)
        with_hit=current.copy()
        with_hit[80,32]=1
        view=SimpleNamespace(**{**vars(route.observation),'grid':with_hit})
        reason=local_sweep(replace(route,observation=view),(0.,0.,0.),.04,0.,.15)
        self.assertEqual(reason,'measured_contact')
        self.assertEqual(reason.witness['layer'],'current_depth')

    def test_rebased_unknown_cell_does_not_veto_the_quantized_pair(self):
        case=retention.RetentionRecoveryTest()
        case.setUp()
        packet=case.packet(10.1)
        grid,static,*_=packet.prepared_layers
        grid.fill(0)
        static.fill(0)
        # The field run repeatedly rejected this cell at the right-front corner.
        grid[73,32]=static[73,32]=-1
        ready=PreparedGrid(packet,unresolved_contact=True,unresolved_contact_at=10.0,
                           contact_reference_at=10.0)
        base=case.route(10.1)
        view=SimpleNamespace(**{**vars(base.observation),'grid':grid})
        route=replace(base,observation=view,cells=grid,depth_evidence=ready)
        self.assertIsNone(local_sweep(route,(0.,0.,0.),.1,0.,.1))
        self.assertIsNone(validate_execution_view(route,ready,((10.1,0.,0.,True),),case.model,
                                                  10.1,(4,4),require_current_depth=True))
        self.assertEqual(grid[73,32],-1)

    def test_tail_occupancy_blocks_only_the_turn_that_sweeps_it(self):
        case=retention.RetentionRecoveryTest()
        case.setUp()
        route=case.route(10.1)
        g=route.observation.grid.copy()
        row=int(np.floor((-.225-ORIGIN[1])/RESOLUTION))
        col=int(np.floor((-.226-ORIGIN[0])/RESOLUTION))
        g[row,col]=1
        view=SimpleNamespace(**{**vars(route.observation),'grid':g})
        route=replace(route,observation=view,cells=g)
        right=local_sweep(route,(0.,0.,0.),0.,-.6,.68)
        self.assertEqual(right,'measured_contact')
        self.assertEqual(right.witness['cell'],[row,col])
        self.assertIsNone(local_sweep(route,(0.,0.,0.),0.,.6,.68))
        self.assertIsNone(local_sweep(route,(0.,0.,0.),.1,0.,.1))

    def test_revalidating_same_history_contact_does_not_move_the_fence(self):
        fixture=execution.ActionExecutionTest()
        fixture.setUp()
        case=retention.RetentionRecoveryTest()
        case.setUp()
        old=case.packet(10.,contact=(80,32))
        case.retention.update(old,((10.,0.,0.,True),),case.model)
        packet=case.packet(10.05,one_clear=True)
        wheels=((10.,0.,0.,True),(10.05,0.,0.,True),(10.10,0.,0.,True))
        occupied,_=case.retention.update(packet,wheels,case.model)
        ready=PreparedGrid(packet,occupied=occupied,retained_sources=case.retention.provenance(packet,occupied))
        reason=validate_execution_view(case.route(10.),ready,wheels,case.model,10.1,(4,4))
        fixture.ctl.last_pair=(0,0)
        fixture.ctl.history.append((10.1,0.,0.,True))
        fixture.ctl._finish(reason,10.1,barrier=True)
        fixture.ctl._finish(reason,10.2,barrier=True)
        self.assertEqual(fixture.ctl.not_before,10.)
        self.assertEqual((reason.witness['source_cap'],reason.witness['source_exposure']),(old.cap,10.))
        fixture.ctl.last_pair=(4,4)
        fixture.ctl._finish(reason,10.23,barrier=True)
        self.assertEqual(fixture.ctl.not_before,10.23)

    def test_clear_seen_between_plans_is_not_undone_by_the_old_route(self):
        case=retention.RetentionRecoveryTest()
        case.setUp()
        contact=(80,32)
        independent=(77,29)
        old=case.packet(10.,contact=contact)
        case.retention.update(old,case.wheels(10.,10.),case.model)
        grid,_,dynamic,_=old.prepared_layers
        old_ready=PreparedGrid(old,retention_reference_at=10.)
        view=SimpleNamespace(**vars(case.route(10.).observation),epoch=1,dynamic=dynamic)
        view.grid=grid
        cells=grid.copy()
        cells[independent]=1
        route=replace(case.route(10.),observation=view,cells=cells,depth_evidence=old_ready)
        clearing=case.packet(10.05,one_clear=True)
        clearing.prepared_layers[0][contact]=0
        case.retention.update(clearing,case.wheels(10.,10.05),case.model)
        newest=case.packet(10.1,one_clear=True)
        occupied,_=case.retention.update(newest,case.wheels(10.,10.1),case.model)
        ready=PreparedGrid(newest,occupied=occupied,retention_reference_at=10.)
        self.assertEqual(newest.prepared_layers[0][contact],-1)
        self.assertFalse(ready.occupied[contact])
        obs,cells,_=_updated_view(route,newest,*newest.prepared_layers[:3],
                                 (0.,0.,0.),(0.,0.,0.),10.1,ready)
        self.assertEqual(cells[contact],-1)
        self.assertEqual(cells[independent],1)
        self.assertEqual(obs.grid[contact],-1)
        # An unmatched or pending reference does not prove removal.
        _,cells,_=_updated_view(route,newest,*newest.prepared_layers[:3],
                               (0.,0.,0.),(0.,0.,0.),10.1,PreparedGrid(newest))
        self.assertEqual(cells[contact],1)

    @unittest.skipUnless((handoff.LEGACY/'continuous_follow/navigation_runtime.py').is_file(),
                         'uses the board wheel model without opening a device')
    def test_cold_start_and_short_follow_with_blind_zone_unchanged(self):
        case=handoff.FastControlHandoffTest()
        unknown=np.full(retention.GRID_SHAPE,-1,np.int8)
        unknown[73:88,50:70]=0
        offer=case.offer
        case.offer=lambda **kw:offer(cells=unknown.copy(),**kw)
        case.setUp()
        self.addCleanup(case.doCleanups)
        support_at=case.base.accepted_at
        case.ctl.tick()
        for _ in range(8):
            self.assertGreater(min(case.tick()),0)
        receipts=[r['receipt'] for ev,r in case.log.rows if ev=='attue_write'
                  and r['receipt']['kind']=='speed' and r['receipt']['acknowledged']]
        self.assertLess(receipts[0]['completed_at']-support_at,1.)
        self.assertGreater(receipts[-1]['completed_at'],receipts[0]['completed_at'])
        self.assertEqual(case.nav.start_cells,0)
        self.assertEqual(case.frontend.peek_control()[0].packet.prepared_layers[0][80,32],-1)

    @unittest.skipUnless((handoff.LEGACY/'continuous_follow/navigation_runtime.py').is_file(),
                         'uses the board wheel model without opening a device')
    def test_retained_wall_reaches_planner_before_it_selects_motion(self):
        case=handoff.FastControlHandoffTest()
        case.setUp()
        self.addCleanup(case.doCleanups)
        # The producer sees the obstacle, but the planner does not consume its
        # original frame. A hole in the next frame must not hide it from planning.
        wall=case.grid.copy()
        wall[68:86,34:38]=1
        case.clock.advance()
        case.ctl.feedback()
        case.offer(cells=wall,wait=False)
        wall_source,_=case.frontend.peek_control()
        case.frontend.poll()
        grid=case.grid.copy()
        grid[68:86,34:38]=-1
        case.clock.advance()
        case.ctl.feedback()
        case.offer(cells=grid,box=(.09,.2,.26,.8),distance=3.,wait=False)
        ready,_=case.frontend.peek_control()
        self.assertTrue(ready.occupied[80,35])
        self.assertEqual(ready.retained_sources.at(80,35),
                         (wall_source.packet.cap,wall_source.packet.depth_exposure_s))
        case.nav.step()
        self.assertEqual(case.nav.route.plan.cap,ready.packet.cap)
        self.assertIs(case.nav.route.depth_evidence,ready)
        self.assertEqual(case.nav.route.observation.grid[80,35],-1)
        self.assertEqual(case.nav.route.cells[80,35],1)
        self.assertNotEqual(case.nav.route.plan.action,'hold')
        self.assertNotEqual(case.nav.route.plan.action,case.base.plan.action)
        packet,_=case.frontend.peek_ready()
        self.assertIs(evidence_for_packet(packet,ORIGIN,RESOLUTION),ready)
        self.assertIsNone(evidence_for_packet(replace(packet,cap=packet.cap+1),ORIGIN,RESOLUTION))
        # The background straight continuation is not allowed to repeatedly
        # republish a prefix already obstructed by the same exact frame.
        self.assertIsNone(refresh_route(case.base,packet,None,case.ctl.history,case.model,
            case.nav.current.exposure_motion,case.clock()))
        case.ctl.tick()
        self.assertTrue(any(case.motor.confirmed_pair))
        self.assertTrue(case.motor.commands and not case.motor.commands[-1].stop)

    @unittest.skipUnless((handoff.LEGACY/'continuous_follow/navigation_runtime.py').is_file(),
                         'uses the board wheel model without opening a device')
    def test_veto_between_writes_records_current_cap_and_does_not_complete_pair(self):
        case=handoff.FastControlHandoffTest()
        case.setUp()
        self.addCleanup(case.doCleanups)
        hazard_cap=[]
        # Match the production adapter's handoff marker after the first guard.
        def guard(intent,*,pair_start=False):
            case.ctl.guard(intent,pair_start=pair_start)
            if pair_start:
                case.ctl._pair_guard_passed=True
        case.motor.guard=guard
        def new_hit():
            case.clock.now+=.015
            g=case.grid.copy()
            g[80,32]=1
            case.offer(cells=g,wait=False)
            hazard_cap.append(case.frontend.peek_control()[0].packet.cap)
        case.motor.between_registers=new_hit
        with self.assertRaisesRegex(RuntimeError,'measured_contact'):
            case.ctl.tick()
        self.assertFalse(case.motor.commands)
        rows=[r for ev,r in case.log.rows if ev=='attue_sweep_veto']
        self.assertEqual((rows[-1]['stage'],rows[-1]['witness']['grid_role']),('write_guard','latest_depth'))
        self.assertEqual(rows[-1]['witness']['source_cap'],hazard_cap[0])
        self.assertEqual(rows[-1]['guard_stage'],'after_first_speed')
        self.assertEqual(rows[-1]['source_age_s'],0.)
