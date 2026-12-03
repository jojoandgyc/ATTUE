import os
import unittest
from pathlib import Path

from scripts.field_handoff_audit import audit, bursts, deadlines, percentile, read_run, stress_replay


def tick(seq,t,cap=1,moving=True):
    return dict(sequence=seq,t=t,cap=cap,left_rpm=3 if moving else 0,right_rpm=3 if moving else 0,
                reason='straight' if moving else 'route_expired')


class TimingEvidenceTests(unittest.TestCase):
    def test_duplicate_refreshes_one_census_not_cross_frame_continuity(self):
        triple=[tick(1,1.),tick(2,1.005),tick(3,1.075)]
        self.assertFalse(bursts(triple)['sustained_episodes'])
        sustained=bursts([tick(1,1.),tick(2,1.050),tick(3,1.10)])
        self.assertEqual(sustained['sustained_episodes'],1)
        self.assertEqual(sustained['sustained_across_observations'],0)
        self.assertEqual(bursts([tick(1,1.),tick(2,1.050),tick(3,1.1,2)])['sustained_across_observations'],1)

    def test_stopped_missing_and_long_gap_split_episodes(self):
        values=[tick(1,1.),tick(2,1.05,moving=False),tick(3,1.1),tick(5,1.14),tick(6,1.4)]
        self.assertEqual(bursts(values)['episodes'],4)

    def test_geometry_may_exist_after_expiry_or_lack_write_budget(self):
        p=dict(cap=7,person_cap=5,plan_ready=10.24,map_exposure=10.,target_exposure=9.95,
               expires=10.25,map_published=10.23,distance_m=.2,angle_rad=0.,action='straight')
        r=deadlines([p],[tick(1,10.23,6),tick(2,10.27,7,False)])[0]
        self.assertEqual(r['deadline_source'],['map'])
        self.assertEqual(r['first_same_cap_tick'],2)
        self.assertAlmostEqual(r['remaining_at_plan_ms'],10.)
        self.assertAlmostEqual(r['first_tick_remaining_ms'],-20.)
        self.assertFalse(r['even_immediate_new_pair_fits'])

    def test_field_delay_closes_unchanged_candidate_on_original_tick(self):
        t=dict(tick(1,1.14),plan_stamps=[1.,1.])
        r=dict(control_ticks=[t],nonzero_writes=[{}],plans=[dict(cap=1,map_exposure=1.,target_exposure=1.,
               map_published=1.08,plan_ready=1.1,detector_received=1.05,range_received=1.06,expires=1.25)])
        profile={'attue_control_view':[dict(published=2.22,exposure=2.)]}
        verdict=stress_replay(r,profile,{'attue_tick':[t]})
        self.assertEqual(verdict['sparse_replay']['nonzero_ticks'],1)
        self.assertTrue(all(a['continuity']['nonzero_ticks']==0 for a in verdict['stress']))
        self.assertEqual(percentile([1.,5.,9.],50),5.)


@unittest.skipUnless(os.environ.get('ATTUE_1944_RUN'),'set ATTUE_1944_RUN for the original marked field tape')
class RecordedDeadlineTests(unittest.TestCase):
    def test_full_control_tape_reproduces_every_field_straight(self):
        run=Path(os.environ['ATTUE_1944_RUN'])
        z=audit(run,read_run(run))
        moves=z['actual_moves']
        self.assertEqual(z['tick_count'],1184)
        self.assertEqual((z['actual_writes'],z['moving_feedback_reads']), (242,0))
        self.assertEqual([x['map_cap'] for x in moves],[525,782,792,796,800])
        self.assertEqual([x['first_same_cap_tick'] for x in moves],[356,526,533,535,539])
        self.assertTrue(all(x['first_tick_reason']=='route_expired' and x['first_tick_remaining_ms']<0 for x in moves))
        self.assertFalse(any(x['even_immediate_new_pair_fits'] for x in moves))
        self.assertFalse(any(x['person_depth_saved'] for x in moves))


if __name__=='__main__':
    unittest.main()
