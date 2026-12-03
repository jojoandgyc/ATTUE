import math
from pathlib import Path
import json
import tempfile
import unittest
from xml.etree import ElementTree

from attue.planner import (DIRECTIONS, STEP_ANGLE, Footprint, Grid, Pose, Segment, assess_start,
                           path_is_valid, plan_follow, plan_grid, pose_clear, primitives,
                           swept_clear)
from attue.simulation import main, scenes


class PlannerTests(unittest.TestCase):
    def test_axle_on_body_edge(self):
        self.assertEqual(Footprint(.9, 0., .62).rear, 0.)
        for dimensions in ((0., 0., .62), (.9, -.01, .62), (.9, .1, 0.)):
            with self.assertRaises(ValueError):
                Footprint(*dimensions)

    @classmethod
    def setUpClass(cls):
        cls.body = Footprint(front=.46,rear=.19,width=.62)
        cls.scenes = {s.key:s for s in scenes()}
        cls.plans = {k:plan_follow(s.grid,s.start,s.target,cls.body)
                     for k,s in cls.scenes.items()}

    def test_primitive_endpoints_are_exact_lattice_poses(self):
        for i in range(len(DIRECTIONS)):
            for action in primitives(i,.1):
                pose = Pose(0.,0.,i*STEP_ANGLE)
                for seg in action.segments:
                    pose=seg.advance(pose)
                self.assertAlmostEqual(pose.x,action.dx*.1)
                self.assertAlmostEqual(pose.y,action.dy*.1)
                self.assertAlmostEqual(pose.yaw,(i+action.dh)*STEP_ANGLE)

    def test_open_and_narrow_door_pass_straight_to_standoff(self):
        for k in ("open","door"):
            plan=self.plans[k]
            self.assertEqual(plan.status,"found")
            self.assertEqual({a.kind for a in plan.actions},{"straight"})
            last=list(plan.sample())[-1]
            self.assertAlmostEqual(last.y,plan.start.y)
            self.assertLessEqual(abs(math.dist((last.x,last.y),self.scenes[k].target)-1.4),.12)

    def test_partition_rejects_straight_but_uses_arcs_to_pass(self):
        s=self.scenes["partition"]
        plan=self.plans["partition"]
        self.assertEqual(plan.status,"found")
        self.assertFalse(swept_clear(s.grid,s.start,Segment(2.,0.),self.body,s.target,.22))
        self.assertTrue(any("left" in a.kind for a in plan.actions))
        self.assertTrue(any("right" in a.kind for a in plan.actions))
        self.assertGreater(max(p.y for p in plan.sample()),1.8+self.body.width/2)

    def test_turn_in_place_and_sealed_route(self):
        self.assertEqual(self.plans["sealed"].status,"unreachable")
        turn=self.plans["turn"]
        self.assertEqual(turn.status,"found")
        first=turn.actions[0].segments[0]
        self.assertNotEqual(first.angle,0)
        self.assertEqual(first.distance,0)

    def test_all_reported_routes_pass_independent_dense_sampling(self):
        for key,p in self.plans.items():
            if p.status!="found":
                self.assertEqual(p.actions,())
                continue
            s=self.scenes[key]
            self.assertTrue(path_is_valid(s.grid,p,self.body,s.target))
            for pose in p.sample(.012):
                self.assertTrue(pose_clear(s.grid,pose,self.body,s.target,.22))

    def test_rotation_corner_hits_midway_while_endpoints_are_clear(self):
        rows=[list("."*40) for _ in range(40)]
        pose=Pose(1.,1.,0)
        seg=Segment(0.,math.pi/2)
        for cell in ("#","?"):
            rows[27][27]=cell
            grid=Grid(["".join(row) for row in rows],.05)
            body=Footprint(.57,.16,.20)
            self.assertTrue(pose_clear(grid,pose,body,(1.8,1.8),.1))
            self.assertTrue(pose_clear(grid,seg.advance(pose),body,(1.8,1.8),.1))
            self.assertFalse(swept_clear(grid,pose,seg,body,(1.8,1.8),.1))

    def test_unknown_near_chassis_and_world_origin(self):
        s=self.scenes["open"]
        a=[list(row.replace(".","0").replace("?","x")) for row in s.grid.rows]
        cells=[[-1 if v=="x" else 0 for v in row] for row in a]
        cells[15][9]=-1
        kw=dict(start=(10.9,-8.45,0),target_xy=(14.9,-8.45),follow_distance=1.4,front=.46,rear=.19)
        self.assertEqual(plan_grid(cells,(10.,-10.),.1,**kw)["status"],"start_blocked")
        cells[15][9]=0
        result=plan_grid(cells,(10.,-10.),.1,**kw)
        self.assertEqual(result["status"],"found")
        self.assertAlmostEqual(result["poses"][0][0],10.9)
        self.assertAlmostEqual(result["poses"][-1][1],-8.45)
        self.assertEqual(plan_grid(cells,(10.,-10.),.1,**kw,max_expansions=1)["status"],"search_limit")

    def test_person_fills_swept_path(self):
        grid=self.scenes["open"].grid
        s=Pose(1.1,1.1,0.)
        self.assertFalse(swept_clear(grid,s,Segment(1.7,0.),self.body,(2.1,1.1),.22))

    def test_only_initial_interior_unknown_can_be_waived(self):
        cells = [[0]*48 for _ in range(15)]
        cells[7][10] = -1
        args = dict(start=(11.05,20.75,0), target_xy=(14.25,20.75), front=.42, rear=.24)
        strict = plan_grid(cells,(10.,20.),.1,**args)
        self.assertEqual(strict["status"], "start_blocked")
        self.assertEqual(strict["start_assessment"]["unknown_inside"], [[7,10]])
        loose = plan_grid(cells,(10.,20.),.1,**args,known_current_body=True)
        self.assertTrue(loose["start_assessment"]["known_current_body_clear"])
        self.assertEqual(loose["status"], "found")
        self.assertEqual(cells[7][10], -1)
        for row in cells:
            row[18] = -1
        # The new unknown wall is outside the initial chassis. It remains solid during every expansion.
        blocked = plan_grid(cells,(10.,20.),.1,**args,known_current_body=True)
        self.assertEqual(blocked["status"], "unreachable")
        self.assertGreater(blocked["expanded"], 0)

    def test_rotated_containment_uses_entire_square_and_preserves_occupied(self):
        cells = [[0]*40 for _ in range(40)]
        args = dict(start=(1.05,1.05,math.pi/4), target_xy=(3.,2.7), front=.42, rear=.24)
        cells[10][10] = -1
        cells[12][8] = -1  # Centre is in the rotated body, its outer corner lies outside.
        cells[11][11] = 1
        evidence = assess_start(cells,(0.,0.),.1,**args)
        self.assertEqual(evidence["unknown_inside"], [[10,10]])
        self.assertEqual(evidence["unknown_boundary"], [[12,8]])
        self.assertEqual(evidence["occupied"], [[11,11]])
        self.assertEqual(plan_grid(cells,(0.,0.),.1,**args,known_current_body=True)["status"],"start_blocked")
        cells[12][8] = 0
        self.assertFalse(assess_start(cells,(0.,0.),.1,**args)["known_current_body_clear"])
        cells[11][11] = 0
        cells[12][8] = -1
        self.assertFalse(assess_start(cells,(0.,0.),.1,**args)["known_current_body_clear"])

    def test_boundary_contact_off_map_and_person_are_independent_blockers(self):
        cells = [[0]*30 for _ in range(30)]
        args = dict(target_xy=(2.5,1.5), front=.42, rear=.24)
        for x,what in ((.23,"outside_map"),(.24,"map_edge_contact")):
            result = plan_grid(cells,(0.,0.),.1,start=(x,1.5,0),**args,known_current_body=True)
            self.assertTrue(result["start_assessment"][what])
            self.assertEqual(result["status"],"start_blocked")
        args["target_xy"] = (.7,1.5)
        person = assess_start(cells,(0.,0.),.1,start=(.6,1.5,0),**args)
        self.assertTrue(person["target_overlap"])
        self.assertFalse(person["known_current_body_clear"])

    def test_goal_across_wall_at_right_distance_is_rejected(self):
        s=self.scenes["sealed"]
        p=plan_follow(s.grid,Pose(1.9,1.55,0.),(3.3,1.55),self.body)
        self.assertEqual(p.status,"unreachable")

    def test_cli_exports_map_and_predicted_paths(self):
        with tempfile.TemporaryDirectory() as out:
            main(["--output",out])
            data=json.loads((Path(out)/"routes.json").read_text(encoding="utf-8"))
            self.assertFalse(data["vehicle_motion_executed"])
            self.assertEqual(len(data["cases"]),5)
            document=ElementTree.parse(Path(out)/"routes.svg")
            self.assertIn("Synthetic","".join(document.getroot().itertext()))


if __name__=="__main__":
    unittest.main()

