"""Visible alignment authority through the normal producer and route consumer."""
from dataclasses import replace
import unittest

import numpy as np

from attue.live_alignment import ALIGN_ACTION, BODY_ALIGNMENT_FRAME
from attue.live_planner import LivePlanner
from attue.live_mapping import ORIGIN
from attue.perception import GRID_SHAPE, RESOLUTION
import test_fast_control_handoff2124 as fixtures


@unittest.skipUnless((fixtures.LEGACY/'continuous_follow/navigation_runtime.py').is_file(),
                     'uses the board wheel model without opening a device')
class AlignmentHandoffTest(unittest.TestCase):
    def fixture(self):
        f=fixtures.FastControlHandoffTest()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.nav.visible_alignment=True
        f.frontend.on_ready=f.nav._observations_ready
        return f

    def update(self, f, **changes):
        f.clock.advance()
        f.ctl.feedback()
        f.offer(**changes)
        return f.nav.execution_read(f.clock())

    def test_raw_contact_and_rgb_can_align_while_world_mapper_is_busy(self):
        f=self.fixture()
        f.nav._publish(None,"localization_restarting")
        right,_=self.update(f,box=(.66,.2,.86,.8),publish_range=False)
        self.assertEqual(right.plan.action,ALIGN_ACTION)
        self.assertEqual((right.plan.distance_m,right.plan.frame_id),(0.,BODY_ALIGNMENT_FRAME))
        self.assertLess(right.plan.angle_rad,0.)
        self.assertEqual(right.plan.target_stamp,f.clock())
        self.assertEqual(right.plan.valid_until,right.plan.map_stamp+.25)
        self.assertIsNone(right.plan.search_anchor)
        self.assertEqual(right.plan.epoch,(1,BODY_ALIGNMENT_FRAME))
        self.assertEqual(f.nav._execution_block,"localization_restarting")

        left,_=self.update(f,box=(.14,.2,.34,.8),publish_range=False)
        self.assertEqual(left.plan.action,ALIGN_ACTION)
        self.assertGreater(left.plan.angle_rad,0.)
        self.assertNotEqual(left.plan.target_stamp,right.plan.target_stamp)

    def test_near_distance_hold_releases_only_turning(self):
        f=self.fixture()
        hold=f.full_decision("hold","following_distance")
        f.nav._publish(hold)
        angle,hazard=self.update(f,box=(.62,.19,.86,.81),publish_range=False)
        self.assertIsNone(hazard)
        self.assertEqual((angle.plan.action,angle.plan.distance_m),(ALIGN_ACTION,0.))
        f.nav._publish(f.full_decision("hold","following_distance"))
        source, reason=self.update(f,box=(.42,.2,.58,.8),publish_range=False)
        self.assertEqual((source,reason),(None,"alignment_centered"))

    def test_obstacle_ir_pause_and_untrusted_wheels_still_veto(self):
        f=self.fixture()
        f.nav._publish(None,"localization_restarting")
        blocked=np.ones_like(f.grid)
        route,hazard=self.update(f,box=(.64,.2,.86,.8),publish_range=False,cells=blocked)
        self.assertEqual((route,hazard),(None,"measured_contact"))
        safe,_=self.update(f,box=(.64,.2,.86,.8),publish_range=False)
        self.assertEqual(safe.plan.action,ALIGN_ACTION)
        f.hub.infrared("front_ir",f.clock())
        self.assertEqual(f.nav.validate_execution(safe,f.clock(),(2,-2),f.ctl.history,
                         deceleration_rpm_s=120),"front_ir")
        f.hub.operator("gesture_paused")
        self.assertEqual(f.nav.validate_execution(safe,f.clock(),(2,-2),f.ctl.history,
                         deceleration_rpm_s=120),"gesture_paused")
        f.hub.operator(None)
        f.nav._record_wheel_fault("wheel_vision_disagreement","test_fresh_evidence")
        route,hazard=self.update(f,box=(.64,.2,.86,.8),publish_range=False)
        self.assertEqual((route,hazard),(None,"wheel_vision_disagreement"))

    def test_visible_alignment_does_not_displace_valid_straight_or_exploration(self):
        f=self.fixture()
        straight=f.base
        first,_=self.update(f,box=(.64,.2,.86,.8),publish_range=False)
        self.assertEqual(first.plan.action,"straight")
        navigator=replace(straight,plan=replace(straight.plan,exploration_token=(1,)))
        self.assertEqual(f.nav._visible_execution(navigator,None,f.clock()),(navigator,None))

    def test_current_center_with_old_near_range_withdraws_an_arc_before_next_range(self):
        f=self.fixture()
        self.update(f,box=(.54,.2,.6944,.8),distance=1.582)
        old=f.full_decision("arc_right","fresh_remaining_route")
        old=replace(old,plan=replace(old.plan,distance_m=.306796,angle_rad=-.368155,
                                     direct_target_turn=True))
        f.nav._publish(old)
        for _ in range(8):
            f.clock.advance()
            f.ctl.feedback()
        f.clock.now+=.044
        f.ctl.feedback()
        f.offer(box=(.44374,.2,.60374,.8),publish_range=False,raw=False)
        now=f.clock()
        self.assertGreater(now-old.plan.target_stamp,.35)
        bearing=f.nav.alignment_bearing(now)
        self.assertAlmostEqual(bearing.error_ratio,.02374)
        self.assertIsNone(f.nav.alignment_bearing_interlock(now,bearing))
        self.assertEqual(f.nav._visible_execution(old,None,now),(None,"alignment_centered"))
        detour=replace(old,plan=replace(old.plan,direct_target_turn=False))
        self.assertEqual(f.nav._visible_execution(detour,None,now),(detour,None))

    def test_direct_visible_pivot_uses_small_alignment_and_obstacle_pivot_keeps_path(self):
        f=self.fixture()
        def plan(cells):
            return LivePlanner().plan(cells,np.zeros(GRID_SHAPE,bool),origin=ORIGIN,resolution=RESOLUTION,
                    pose_odom=(0.,0.,0.),target_odom=(2.,-1.2),cap=10,epoch=f.base.plan.epoch,map_stamp=f.clock(),
                    target_id=f.base.plan.target_id,target_stamp=f.clock(),now=f.clock())
        unblocked=plan(f.grid)
        self.assertTrue(unblocked.direct_target_turn)
        self.assertEqual(unblocked.action,"pivot_right")
        route=replace(f.base,plan=unblocked)
        f.nav._publish(route)
        aligned,_=self.update(f,box=(.672,.2,.832,.8),publish_range=False)
        self.assertEqual((aligned.plan.action,aligned.plan.distance_m),(ALIGN_ACTION,0.))
        self.assertLess(aligned.plan.angle_rad,0)
        obstacle=f.grid.copy()
        row=int((.15-ORIGIN[1])/RESOLUTION)
        col=int((1.25-ORIGIN[0])/RESOLUTION)
        obstacle[row,col]=1
        bypass=plan(obstacle)
        self.assertEqual(bypass.action,"pivot_right")
        self.assertFalse(bypass.direct_target_turn)
        detour=replace(route,plan=bypass)
        self.assertEqual(f.nav._visible_execution(detour,None,f.clock()),(detour,None))
