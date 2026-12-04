"""Trial geometry stays separate from the last confirmed search origin."""
from dataclasses import replace
import math
from types import SimpleNamespace

import numpy as np
import pytest

from attue.live_sensor import LiveSensorHub, Person
from attue.planner import Pose
from attue.unified_routes import UnifiedRoutePlanner, _near_goal_legs, _same_destination
from attue.unified_world import UnifiedWorld
from test_perception import H, W, MOUNT, binding, target
from test_unified_routes import START, frame, wait_for


class Scene:
    owner = (1, 3, 5)
    trial = (1, 4, 6)
    original = (.65, .1, .90, .92)
    box = (.42, .16, .54, .88)

    def __init__(self):
        self.now = 9.
        self.hub = LiveSensorHub(MOUNT, lambda: self.now, ir_stop_enabled=False)
        self.hub.operator(None)
        self.hub.binding = binding()
        self.world = UnifiedWorld(SimpleNamespace(motion=lambda *_: (0., 0.)))
        self.world.set_generation(1)
        self.last_wheel = 9.95
        self.post(1, 10., self.original, trial=False)
        assert self.world.observe(Person(1, 1, 10., self.now, self.owner, (3., -.45), 'valid', (), self.now, None))

    def post(self, cap, stamp, box, *, trial=True, previous=None, bad_range=False,
             with_range=True, z=2.4, conflict=False, ambiguous=False, missing_from=None, cross=True,
             filter_rejections=()):
        self.now = stamp+.13
        while self.last_wheel < self.now:
            self.world.update_wheels([(self.last_wheel, 0., 0., True)])
            self.last_wheel += .05
        evt = target(cap, stamp)
        t, c = evt['target'], evt['candidates'][0]
        _, bid, tid = self.trial if trial and cross else self.owner
        t.update(binding=bid, track_id=tid, provisional=trial, bbox=box, appearance_status='supported')
        c.update(track_id=tid, bbox=box, ambiguous=ambiguous)
        if previous:
            c.update(previous_seen_at=previous[0], previous_bbox=previous[1])
        if missing_from is not None:
            t.update(last_seen_at=missing_from, status='searching', detected=False,
                     reason='no_real_detection', bbox=None)
        self.hub.image(cap, stamp, 1, np.ones((H, W),np.uint8))
        self.hub.depth(stamp, 1, np.full((H, W), round(z*1000),np.uint16),
                       dict(source_monotonic=stamp, capture_generation=1, color_capture_monotonic=stamp,
                            depth_capture_monotonic=stamp, color_device_us=round(stamp*1.e6),
                            depth_device_us=round(stamp*1.e6), timestamp_source='color:global,depth:global'))
        self.hub.target(t, [c] if box else [], reacquire={'color_conflict': conflict},
                        filter_rejections=filter_rejections)
        if with_range and box:
            self.hub.range(dict(session_id=1,binding=bid,capture_id=cap,roi_timestamp=stamp,
                                sampled_at=stamp,longitudinal_qualified=not bad_range, source_bbox=box,
                                distance_m=2.4,longitudinal_reason='current_scalar_support'))
        self.hub.take_people(newest_one=True)
        return self.goal()

    def goal(self):
        owner, loss, _, ray = self.hub.map_navigation_inputs(self.owner)
        return self.world.goal(self.now,owner=owner,loss=loss,bearing=ray)


@pytest.mark.parametrize('cross', [True, False])
def test_linked_trial_gets_finite_measured_approach_and_original_anchor_survives(cross):
    s=Scene()
    s.post(2,10.2,s.box,cross=cross)
    g=s.post(3,10.4,s.box,previous=(10.2,s.box),cross=cross)
    assert g.evidence_kind=='provisional_range' and g.seen_at==10.
    assert s.world.metric_owner==s.owner and g.identity==(s.trial if cross else s.owner)
    assert math.dist(g.pose[:2],g.station_xy)==pytest.approx(.30)
    legs=_near_goal_legs(g,Pose(*g.pose))
    assert len(legs)==1 and 0 < legs[0].distance <= .30 and abs(legs[0].angle)<=.25
    assert not _same_destination(g,replace(g,evidence_kind='metric'),Pose(*g.pose))
    assert s.goal()==g
    s.now=10.49  # Computation finished at 10.53. A poll in its past cannot use the range.
    assert (s.goal() is None or s.goal().evidence_kind!='provisional_range')
    m=s.post(4,10.6,None,missing_from=10.4,cross=cross)
    assert m.mode=='search' and m.identity==s.owner and m.seen_at==10.
    assert m.station_xy==m.pose[:2]
    if cross:
        assert m.direction==-1 and m.target_xy==(3.,-.45)


@pytest.mark.parametrize('options', [
    dict(with_range=False),dict(bad_range=True),dict(z=3.4),
    dict(conflict=True),dict(ambiguous=True),dict(previous=(10.19,Scene.box)),
])
def test_candidate_without_measured_and_coherent_support_cannot_issue_trial_distance(options):
    s=Scene()
    s.post(2,10.2,s.box)
    goal=s.post(3,10.4,s.box,**dict({'previous':(10.2,s.box)},**options))
    assert goal is None or (goal.evidence_kind!='provisional_range' and goal.station_xy==goal.pose[:2])


def test_same_capture_withdrawal_and_broken_link_never_reuse_old_trial_range():
    s=Scene()
    s.post(2,10.2,s.box)
    assert s.post(3,10.4,s.box,previous=(10.2,s.box)).evidence_kind=='provisional_range'
    revised=s.post(3,10.4,s.box,previous=(10.2,s.box),conflict=True)
    assert revised is None or revised.evidence_kind!='provisional_range'
    s.post(4,10.5,s.box,previous=(10.4,s.box),with_range=False)
    restarted=s.post(5,10.6,s.box,previous=(10.5,s.box),with_range=False)
    assert restarted is not None and restarted.evidence_kind=='candidate_pending'


def test_single_box_miss_keep_original_search_without_promoting_first_candidate():
    s=Scene()
    first=s.post(2,10.2,s.box)
    assert first.evidence_kind=='candidate_pending'
    m=s.post(3,10.4,None,missing_from=10.2)
    assert m.evidence_kind=='detector_miss' and m.identity==s.owner and m.direction==-1
    assert s.post(4,10.6,None,missing_from=10.201) is None


def test_range_or_visual_revision_revokes_goal_before_metric_worker_runs_again():
    s=Scene()
    s.post(2,10.2,s.box)
    assert s.post(3,10.4,s.box,previous=(10.2,s.box)).evidence_kind=='provisional_range'
    original=s.hub.ranges[(1,10.4)][0]
    s.now+=.01
    s.hub.range(dict(original,longitudinal_qualified=False))
    assert s.goal().evidence_kind=='candidate_pending'
    s.hub.range(original)
    assert s.goal().evidence_kind=='candidate_pending'
    s.hub.take_people(newest_one=True)
    assert s.goal().evidence_kind=='provisional_range'
    event=s.hub.targets[(1,10.4)][0]
    s.hub.target(event['target'],event['candidates'],correction={'pending':True})
    assert s.goal().evidence_kind=='candidate_pending'


def test_successor_with_shifted_bearing_or_large_time_gap_cannot_borrow_previous_distance():
    s=Scene()
    s.post(2,10.2,s.box)
    s.post(3,10.4,s.box,previous=(10.2,s.box))
    newer=(.54,.16,.66,.88)
    assert s.post(4,10.55,newer,previous=(10.4,s.box),with_range=False).evidence_kind=='candidate_pending'
    assert s.post(5,11.0,s.box,previous=(10.55,newer),with_range=False).evidence_kind=='candidate_pending'


def test_same_track_scale_jump_may_steer_but_cannot_borrow_trial_range():
    s=Scene()
    s.post(2,10.2,s.box,cross=False)
    assert s.post(3,10.4,s.box,previous=(10.2,s.box),cross=False).evidence_kind=='provisional_range'
    fragment=(.42,.39,.54,.55)
    assert s.post(4,10.5,fragment,previous=(10.4,s.box),cross=False,with_range=False).evidence_kind=='candidate_pending'
    assert s.post(5,10.6,fragment,previous=(10.5,fragment),cross=False,with_range=False).evidence_kind=='candidate_pending'


def _height_row(box):
    return dict(reason='min_height', score=.91, bbox=[v*n for v,n in zip(box, (W, H, W, H))])


def test_size_only_boxes_retire_left_search_and_turn_right_on_existing_map():
    # Recorded RGB boxes from 19:54. Keep the map fixed and omit range updates
    # to isolate the provisional bearing's effect on an already executing turn.
    samples = (
        (428, 10.212, (.3441, .0288, .4636, .5680)),
        (431, 10.312, (.3695, .0364, .4882, .5634)),
        (434, 10.412, (.4034, .0364, .5190, .5664)),
        (438, 10.546, (.4617, .0317, .5735, .5680)),
        (442, 10.679, (.5247, .0364, .6350, .5769)),
        (447, 10.846, (.5999, .0331, .7143, .5888)),
        (452, 11.013, (.6709, .0316, .7933, .6028)),
    )
    scene = Scene()
    planner = UnifiedRoutePlanner(clock=lambda: scene.now)
    planner.start()
    previous = left_turn = None
    try:
        for cap, stamp, box in samples:
            if 431 < cap < 452:
                current = scene.post(cap, stamp, None, missing_from=10.312, cross=False, with_range=False,
                                     filter_rejections=[_height_row(box)])
            elif cap == 452:
                # The regular MOT box returns without a linked MOT predecessor.
                current = scene.post(cap, stamp, box, cross=False, with_range=False)
            else:
                current = scene.post(cap, stamp, box, previous=previous, cross=False, with_range=False)
            previous = stamp, box
            if cap == 428:  # The next box supplies the second linked observation.
                continue
            assert current.evidence_kind == ('candidate_pending' if cap == 431 else 'size_only_bearing')
            assert current.station_xy == current.pose[:2]
            if cap > 431:
                assert current.mode == 'align'
            planner.submit(current, frame(at=stamp) if cap == 431 else None,
                           session_id='same_owner', epoch=current.epoch, pose=START)
            if cap in (434, 447, 452):
                if cap >= 447:
                    assert current.heading < current.pose[2]
                continue
            wait_for(lambda: planner.latest() is not None and planner.latest().source_cap == cap)
            route = planner.latest()
            if cap == 431:
                left_turn = route
                assert len(route.segments) == 1 and route.segments[0].angle > 0.
                planner.executing(route.revision)
            elif cap == 438:
                assert not route.segments and route.reason == 'edge_alignment_reached'
                assert planner.execution_deadline(left_turn) < scene.now
            else:
                assert len(route.segments) == 1 and route.segments[0].angle < 0.
                assert route.segments[0].distance == 0.
    finally:
        planner.close()


@pytest.mark.parametrize('interruption', ['miss', 'multiple', 'low_score', 'conflict', 'jump', 'late', 'withdraw'])
def test_size_only_steering_requires_unbroken_single_owner_evidence(interruption):
    scene = Scene()
    box = (.32, .04, .44, .58)
    scene.post(2, 10.15, box, cross=False, with_range=False)
    scene.post(3, 10.28, box, previous=(10.15, box), cross=False, with_range=False)
    def post(cap, stamp, rows, *, conflict=False):
        return scene.post(cap, stamp, None, missing_from=10.28, cross=False, with_range=False,
                          conflict=conflict, filter_rejections=rows)
    raw = _height_row(box)
    assert post(4, 10.36, [raw]).evidence_kind == 'size_only_bearing'
    rows = {'miss': [], 'multiple': [raw, raw], 'low_score': [dict(raw, score=.5)],
            'jump': [_height_row((.62, .04, .74, .58))]}.get(interruption, [raw])
    at = 10.76 if interruption == 'late' else 10.50
    if interruption == 'withdraw':
        scene.hub.operator('gesture_paused')
    rejected = post(5, at, rows, conflict=interruption=='conflict')
    assert rejected is None or rejected.evidence_kind != 'size_only_bearing'
    later = post(6, at+.1, [raw])
    assert later is None or later.evidence_kind != 'size_only_bearing'


def test_new_much_nearer_roi_revokes_old_approach_before_metric_reprojection():
    s=Scene()
    s.post(2,10.2,s.box)
    s.post(3,10.4,s.box,previous=(10.2,s.box))
    previous=s.post(4,10.5,s.box,previous=(10.4,s.box),with_range=False)
    assert previous.evidence_kind=='provisional_range' and previous.cap==3
    old=s.hub.ranges[(1,10.4)][0]
    s.hub.range(dict(old, capture_id=4, roi_timestamp=10.5, sampled_at=10.5, distance_m=.75))
    assert s.goal().evidence_kind=='candidate_pending'
