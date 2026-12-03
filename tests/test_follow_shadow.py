"""No-device validation of the body-frame preview and the recorded CAP window."""
from dataclasses import replace
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from attue.follow_shadow import preview_follow
from attue.latest_raw import PreparedGrid
from attue.live_mapping import MappingInput
from attue.live_sensor import Person
from attue.live_session import Navigation
from scripts.replay_follow_shadow import replay


OWNER=(1,2,2)
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"runs/run_20261125_162703_5929662e"


class Model:
    max_rpm=300

    @staticmethod
    def motion(left, right):
        return (left+right)*.816814/120.,math.radians(1.6*(right-left))


def grid(code=0, *, hit=False, unresolved=False):
    cells=np.full((160,150),code,np.int8)
    if hit:
        cells[80,33]=1
    if code==-1:
        cells[3,3]=0  # valid depth not intersecting the chassis sweep
    packet=MappingInput(1300,1,1_000_000,1_000_100,10.,10.0001,None,None,{},
                        prepared_layers=(cells,cells,np.zeros_like(cells,bool),None))
    return PreparedGrid(packet,unresolved_contact=unresolved)


class FollowShadowTest(unittest.TestCase):
    now=10.14
    person=Person(1299,1,10.,10.1,OWNER,(3.2,0.),"valid",(),10.09,10.1)
    wheels=((9.96,0.,0.,True),(10.10,0.,0.,True))

    def preview(self, ready, *, person=None, authority=(1,OWNER), interlock=False, wheels=None, now=None):
        return preview_follow(ready,self.person if person is None else person,
            self.wheels if wheels is None else wheels,Model(),self.now if now is None else now,
            authority=authority,interlock=interlock,camera_xy=(1.,0.))

    def test_clear_short_forward_without_localization_frame_or_actuator(self):
        p=self.preview(grid())
        self.assertEqual((p.status,p.preview_rpm,p.depth_cap,p.target_cap),
                         ("preview_only",(12,12),1300,1299))
        self.assertFalse(hasattr(p,"plan"))
        for y, sign in ((.2,1),(-.2,-1)):
            preview=self.preview(grid(),person=replace(self.person,xy=(3.2,y)))
            self.assertEqual(preview.status,"preview_only")
            self.assertGreater(sign*(preview.preview_rpm[1]-preview.preview_rpm[0]),0)

    def test_never_promotes_unknown_retained_contacts_or_invalid_range(self):
        cases=((grid(-1),self.person,"unknown_swept_space"),
               (grid(hit=True),self.person,"measured_contact"),
               (grid(unresolved=True),self.person,"measured_contact_alignment_unavailable"),
               (grid(),replace(self.person,status="mixed_torso_depth",xy=None),"waiting_for_registered_target"),
               (grid(),replace(self.person,authority_s=10.),"waiting_for_registered_target"),
               (grid(),replace(self.person,xy=(2.4,0.)),"following_distance"))
        for ready,person,status in cases:
            with self.subTest(status=status):
                p=self.preview(ready,person=person)
                self.assertEqual((p.status,p.preview_rpm),(status,(0,0)))

    def test_original_clocks_wheel_continuity_and_guard_are_required(self):
        for kwargs,status in ((dict(interlock="front_ir"),"front_ir"),
                              (dict(interlock="gesture_paused"),"gesture_paused"),
                              (dict(interlock=None),"interlock_unverified"),
                              (dict(authority=(2,OWNER)),"owner_or_camera_changed"),
                              (dict(now=10.30),"stale_or_future_observation"),
                              (dict(wheels=((9.8,0.,0.,True),)),"wheel_history_gap"),
                              (dict(wheels=((9.96,0.,0.,True),(10.10,0.,0.,False))),"wheel_history_gap"),
                              (dict(person=replace(self.person,published_s=10.2)),"stale_or_future_observation")):
            with self.subTest(status=status):
                p=self.preview(grid(),**kwargs)
                self.assertEqual((p.status,p.preview_rpm),(status,(0,0)))

    def test_wait_reasons_distinguish_measured_xy_from_unusable_pose_and_rate_limit(self):
        rows=[]
        nav=Navigation(None,dict(camera_x_m=1.,camera_y_m=0.),
                       SimpleNamespace(emit=lambda kind,**fields:rows.append((kind,fields))),ROOT)
        nav.epoch_start=10.05
        nav.people={1:replace(self.person,xy=None,status="mixed_torso_depth"),2:self.person}
        obs=SimpleNamespace(cap=1300,depth_exposure_s=10.05)
        chosen,counts=nav._select_metric(1,OWNER,obs,10.14,-math.inf)
        self.assertIsNone(chosen)
        self.assertEqual(counts["exposure_pose_unavailable"],1)
        self.assertEqual(counts["missing_xy_by_status"],{"mixed_torso_depth":1})
        for now in (10.14,10.16,10.24,10.35):
            nav._trace_plan_wait("waiting_for_metric_target",now,obs,metric_rejections=counts)
        self.assertEqual([r[1]["suppressed"] for r in rows],[0,2])

    @unittest.skipUnless((RUN/"events.jsonl").is_file(),"requires the original 2026-11-25 field run")
    def test_cap_1215_1318_sparse_record_keeps_unavailable_geometry_blocked(self):
        result=replay(RUN,1215,1318,wheel_model=Model())
        self.assertFalse(result["hardware_opened"])
        self.assertEqual(result["motor_writes"],0)
        self.assertEqual(result["recorded"]["plan_caps"],[1215,1216,1217,1218,1318])
        self.assertEqual(result["recorded"]["causal_scene_count"],16)
        self.assertEqual(result["preview_outcomes"],{"target_depth_not_archived":19,
                         "stale_or_future_observation":1,"mixed_torso_depth":1})
        details={r["target_cap"]:r for r in result["preview_details"]}
        foreground=details[1236]
        self.assertEqual(foreground["metric_confidence"],"range_confirmed_foreground_component")
        self.assertAlmostEqual(foreground["torso_z_m"],1.595,places=3)
        self.assertGreater(foreground["grid_age_ms"],250.)
        self.assertLess(foreground["target_age_ms"],350.)
        self.assertEqual(foreground["preview_rpm"],(0,0))
        next_view=foreground["next_fresh_control_view"]
        self.assertEqual(next_view["cap"],1240)
        self.assertAlmostEqual(next_view["wait_ms"],16.39,places=1)
        self.assertFalse(next_view["archived_cells"])
        self.assertEqual(details[1263]["metric_status"],"mixed_torso_depth")


if __name__=="__main__":
    unittest.main()