"""A fast pan can move a continuous person's image farther than the 15% box gate."""
from types import SimpleNamespace

import numpy as np
import pytest

from attue.live_sensor import LiveSensorHub, Person
from attue.unified_world import UnifiedWorld
from test_perception import H, MOUNT, W, binding, target


class TurningTrial:
    def __init__(self, yaw_rate=.55):
        self.now = 9.9
        self.hub = LiveSensorHub(MOUNT, lambda: self.now, ir_stop_enabled=False)
        self.hub.calibration(binding())
        self.hub.operator(None)
        self.world = UnifiedWorld(SimpleNamespace(motion=lambda left, right: (0., yaw_rate)))
        self.world.set_generation(1)
        self.world.update_wheels([(9.9 + i*.05, 0, 0, True) for i in range(30)])
        self.post(1, 10., .25, trial=False)
        assert self.world.observe(Person(1, 1, 10., self.now, (1,3,5), (3.4,.7),
                                         'valid', (), self.now, None))
        self.previous = None

    def post(self, cap, stamp, center, *, trial=True, depth=2.6, ambiguous=False, extra=False):
        self.now = stamp + .08
        box = (center-.075,.12,center+.075,.79)
        t = target(cap, stamp)['target']
        if trial:
            t.update(binding=4, track_id=6)
        t.update(bbox=box, provisional=trial, appearance_status='supported')
        c = dict(track_id=t['track_id'], bbox=box, ambiguous=ambiguous)
        if trial and self.previous is not None:
            c.update(previous_seen_at=self.previous[0], previous_bbox=self.previous[1])
        self.hub.image(cap, stamp, 1, np.ones((H,W),np.uint8))
        self.hub.target(t, [c, dict(c,track_id=8)] if extra else [c])
        if depth is not None:
            self.hub.range(dict(session_id=1,binding=t['binding'],capture_id=cap,
                                roi_timestamp=stamp, sampled_at=stamp, longitudinal_qualified=True,
                                source_bbox=box,distance_m=depth))
        self.previous = stamp, box

    def verdict(self):
        owner, loss, _, ray = self.hub.map_navigation_inputs(self.world.metric_owner)
        corrected = self.world.compensate_trial_bearing(loss, MOUNT)
        return loss, corrected, self.world.goal(self.now, owner=owner, loss=corrected, bearing=ray)


def test_reprojected_box_can_steer_without_promoting_trial_or_borrowing_distance():
    s=TurningTrial()
    s.post(2,10.18,.36)
    s.post(3,10.78,.64)
    ordinary, corrected, g = s.verdict()
    assert ordinary.search_bearing is None and ordinary.direction == 1
    assert corrected.search_bearing.cap == 3
    assert g.direction == -1 and g.heading < g.pose[2] and g.station_xy == g.pose[:2]
    assert g.identity == s.world.metric_owner == (1,3,5)
    assert corrected.trial_metric is None and corrected.search_bearing.chain_start is None
    # A revised source cannot retain a range which was explicitly withdrawn.
    key=(1,10.18)
    s.hub.range(dict(s.hub.ranges[key][0], longitudinal_qualified=False))
    assert s.verdict()[1].search_bearing is None


@pytest.mark.parametrize('rate,first,last,two,ambiguous,previous_missing', [
    (0.,.36,.64,False,False,False),
    (-.55,.36,.64,False,False,False),
    (.55,.36,.64,True,False,False),
    (.55,.36,.64,False,True,False),
    (.55,.36,.64,False,False,True),
])
def test_unexplained_jump_or_unqualified_candidate_cannot_override_search(
        rate,first,last,two,ambiguous,previous_missing):
    s=TurningTrial(rate)
    s.post(2,10.18,first,depth=None if previous_missing else 2.6)
    s.post(3,10.78,last,ambiguous=ambiguous,extra=two)
    original,corrected,goal=s.verdict()
    assert corrected is original


@pytest.mark.parametrize('depth', [None, 1.2, float('nan')])
def test_current_depth_must_support_the_same_world_position(depth):
    s=TurningTrial()
    s.post(2,10.18,.36)
    s.post(3,10.78,.64,depth=depth)
    original,corrected,_=s.verdict()
    assert corrected is original


def test_changed_coordinate_scope_does_not_supply_measured_rotation():
    s=TurningTrial()
    s.post(2,10.18,.36)
    s.post(3,10.78,.64)
    original,_,_=s.verdict()
    assert original.turn_observations
    s.world.set_generation(2)
    assert s.world.compensate_trial_bearing(original,MOUNT) is original


def test_linked_boxes_can_steer_on_arrival_and_the_new_range_can_revoke_that_turn():
    s = TurningTrial()
    s.post(2, 10.10, .32)
    s.post(3, 10.18, .36)
    s.post(4, 10.78, .64, depth=None)
    original, corrected, goal = s.verdict()
    assert corrected.direction == -1 and goal.station_xy == goal.pose[:2]
    assert corrected.trial_metric is None and corrected.turn_observations.current_depth is None
    revised = dict(s.hub.ranges[(1,10.18)][0], capture_id=4, roi_timestamp=10.78, sampled_at=10.78,
                   source_bbox=s.previous[1], distance_m=.7)
    s.hub.range(revised)
    assert s.verdict()[2].direction == original.direction
    s.hub.range(dict(revised, distance_m=2.6))
    assert s.verdict()[2].direction == -1
    evt = s.hub.targets[(1,10.78)][0]
    s.hub.target(evt['target'], evt['candidates'], correction={'pending':True})
    assert s.verdict()[1].turn_observations is None
