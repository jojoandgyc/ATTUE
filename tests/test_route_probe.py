import unittest

import numpy as np

from attue.planner import Action, Footprint, Grid, Plan, Pose, Segment
from attue.route_probe import observed_prefix, probe


class ShadowProbeTests(unittest.TestCase):
    def setUp(self):
        self.body = Footprint(front=.33,rear=.17,width=.31)
        self.cells = np.zeros((23,48),np.int8)
        self.origin = (-.85,-1.15)

    def probe(self):
        return probe(self.cells,self.origin,.1,(3.1,0.),self.body,1.4,1200)

    def test_unknown_wall_is_crossed_only_in_shadow(self):
        self.cells[:,20:22] = -1
        result = self.probe()
        self.assertEqual(result["shadow_status"],"found")
        self.assertFalse(result["execution_authorized"])
        self.assertGreater(result["arc_length_m"],1.5)
        self.assertAlmostEqual(result["incremental_prefix"]["distance_m"],.82,delta=.021)
        self.assertEqual(result["incremental_prefix"]["first_blocker"]["kind"],"unknown")

    def test_measured_wall_blocks_both_searches(self):
        self.cells[:,20:22] = 1
        result = self.probe()
        self.assertNotEqual(result["shadow_status"],"found")
        self.assertEqual(result["shadow_poses_m_rad"],[])

    def test_rear_boundary_unknown_is_left_behind(self):
        # A cell crossing the rear edge is a strict start blocker. Forward
        # movement cannot enter any of its previously unoccupied area.
        self.cells[11,6] = -1
        result = self.probe()
        self.assertEqual(result["strict_status"],"start_blocked")
        self.assertEqual(result["strict_prefix"]["distance_m"],0)
        self.assertTrue(result["incremental_prefix"]["complete"])
        self.assertGreater(result["incremental_prefix"]["distance_m"],1.5)

    def test_newly_swept_turn_corner_remains_unknown(self):
        cells = [list("."*40) for _ in range(40)]
        cells[27][27] = "?"
        grid = Grid(["".join(r) for r in cells],.05)
        segment = Segment(0.,1.5707963267948966)
        arc = Action("pivot_left",(segment,),0,0,2)
        plan = Plan("found",Pose(1.,1.,0.),(arc,),1)
        answer, _ = observed_prefix(grid,plan,Footprint(.57,.16,.20),new_area=True)
        self.assertFalse(answer["complete"])
        self.assertEqual(answer["first_blocker"]["cell_rc"],[27,27])
        self.assertEqual(answer["distance_m"],0)
        self.assertGreater(answer["absolute_turn_deg"],0)


if __name__ == "__main__":
    unittest.main()
