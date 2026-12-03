import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from scripts.replay_gesture_handoff import ArchiveMapper, ReleasedState, archive_events, replay


class ReplayEvidenceTests(unittest.TestCase):
    def test_archive_order_pair_available_and_exact_capture(self):
        rows = [
            dict(event='capture',emitted_at=1.03,capture_id=5,captured_at=1.,
                 camera_timing=dict(capture_generation=1,timestamp_source='color:global,depth:system')),
            dict(event='near_field',emitted_at=1.21,near_field=dict(sampled_at=1.)),
            dict(event='camera_registered_pair',emitted_at=1.08,status='published',
                 capture_generation=1,source_monotonic=1.,registered_published_monotonic=1.07),
            dict(event='attue_tick',emitted_at=1.23,t=1.15,reason='gesture_waiting'),
            dict(event='gesture_identity_confirmation',emitted_at=1.22,accepted=True,owner=[1,1,1])]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/'events.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows),encoding='utf-8')
            ev,_,_=archive_events(p,{(1,5)})
            self.assertEqual([(a.t,a.kind) for a in ev],[
                (1.03,'capture'),(1.15,'attue_tick'),(1.21,'registered'),(1.22,'gesture_identity_confirmation')])
            self.assertEqual(ev[2].data['domains'],'color:global,depth:system')
            ev,_,_=archive_events(p,{(2,5)})
            self.assertNotIn('registered',[a.kind for a in ev])
            ev,_,_=archive_events(p,{(1,5)},40.)
            self.assertAlmostEqual(next(a.t for a in ev if a.kind=='registered'),1.11)

    def test_interlock_and_exact_owner_still_govern_memory_sink(self):
        h = SimpleNamespace(interlock=lambda now:None,authority=lambda:(1,(1,1,1)))
        def route_interlock(now, generation, plan):
            return h.interlock(now) or (None if h.authority()==(generation,plan.target_id)
                                          else 'owner_or_camera_changed')
        h.route_interlock = route_interlock
        s = ReleasedState(h)
        s.reason = None
        s.route = SimpleNamespace(observation=SimpleNamespace(camera_generation=1),
                                  plan=SimpleNamespace(target_id=(1,1,1)))
        self.assertEqual(s.read(1)[1],'gesture_identity_unconfirmed')
        s.confirmed=(1,1,1)
        self.assertIsNone(s.read(1)[1])
        h.authority=lambda:(1,(1,1,2))
        self.assertIsNone(s.read(1)[0])
        h.interlock=lambda now:'ir_stop'
        self.assertEqual(s.read(1)[1],'ir_stop')

    def test_unsaved_grid_cannot_certify_free_or_bridge_localization_loss(self):
        s = ArchiveMapper(Path('.'),{})
        row=dict(epoch=(1,2),cap=9,pose=None,exposure=1.,quality='reset',reason='initializing',inliers=0)
        s.release(row,1.3)
        self.assertIsNone(s.latest().pose)
        self.assertTrue((s.latest().static==-1).all())
        s.release(dict(row,cap=10,pose=(1,0,0)),1.4)
        self.assertIsNone(s.latest().pose)


@unittest.skipUnless(os.environ.get('ATTUE_1903_RUN'),'set ATTUE_1903_RUN to the original 19:03 archive')
class RecordedGestureHandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = replay(Path(os.environ['ATTUE_1903_RUN']),
                            Path(os.environ.get('ATTUE_LEGACY_ROOT',str(Path.home()/'Desktop/rk_car_runtime_module'))),
                            measured=False)

    def test_close_person_retreat_plan_before_reset_is_not_retroactively_admitted(self):
        z=self.result
        self.assertEqual(z['original']['writes'],201)
        self.assertEqual(z['original']['nonzero_writes'],0)
        self.assertEqual(z['preconfirmation_nonzero'],0)
        plans=[p for p in z['plans'] if p['cap']==193 and p['person_cap']==193]
        self.assertTrue(plans)
        for p in plans:
            self.assertAlmostEqual(p['camera_target_m'],1.30082,places=3)
            self.assertEqual(p['action'],'reverse')
            self.assertAlmostEqual(p['distance_m'], -.1, places=2)
        self.assertFalse(any(w['cap']==193 for w in z['nonzero_writes']))
        self.assertFalse(any(a['cap']==193 for a in z['execution_admissions']))
        # This recorded source predates the latest localization-reset barrier.
        # Its plan can still be calculated, but cannot establish a new action.
        # Admission TTL and an already accepted execution's lifetime differ.
        reset=max((tick for tick in z['control_ticks']
                   if tick['reason']=='localization_restarting' and tick['t']<=plans[0]['plan_ready']),
                  key=lambda tick:tick['t'])
        self.assertLess(plans[0]['map_exposure'],reset['t'])
        self.assertTrue(any(tick['reason']=='awaiting_route' and tick['left_rpm']==tick['right_rpm']==0
                            for tick in z['control_ticks']
                            if plans[0]['plan_ready']<=tick['t']<=plans[0]['expires']+.1))

    def test_admitted_actions_keep_original_source_expiry_and_finite_execution_deadline(self):
        writes=self.result['nonzero_writes']
        self.assertTrue(writes)
        admissions={a['execution_id']:a for a in self.result['execution_admissions']}
        for write in writes:
            admission=admissions[write['execution_id']]
            self.assertEqual(write['map_stamp'],admission['map_exposure'])
            self.assertEqual(write['target_stamp'],admission['target_exposure'])
            self.assertEqual(write['source_expires'],admission['source_expires_at'])
            self.assertLessEqual(max(write['map_stamp'],write['target_stamp']),admission['admitted_at'])
            self.assertLess(admission['admitted_at'],write['source_expires'])
            self.assertLessEqual(admission['admitted_at'],write['t'])
            self.assertLess(write['t'],write['execution_expires_at'])
        self.assertTrue(any(w['t']>=w['source_expires'] for w in writes))

    def test_observed_far_person_gets_a_simulated_forward_write_in_time(self):
        z=self.result
        writes=z['nonzero_writes']
        for w in writes:
            if min(w['rpm'])<=0:
                continue
            for p in reversed(z['plans']):
                if (p['cap']==w['cap'] and p['camera_target_m'] is not None and p['camera_target_m']>1.47
                        and p['plan_ready']<=w['t']<p['expires']
                        and p['map_exposure']==w['map_stamp'] and p['target_exposure']==w['target_stamp']
                        and p['map_source']=='current_rgbd_visual_anchor_wheels'
                        and p['depth_seen'] is not None and p['depth_seen']<=p['plan_ready']
                        and p['person_depth_seen'] is not None and p['person_depth_seen']<=p['plan_ready']
                        and p['detector_received']<=p['plan_ready']
                        and (p['range_received'] is None or p['range_received']<=p['plan_ready'])
                        and p['archived_scalar_reference'] is not None and p['archived_scalar_reference'][1]>1.47):
                    return
        self.fail('No fresh forward write from recorded depth and an already received metric target beyond the distance band')


if __name__=='__main__':
    unittest.main()
