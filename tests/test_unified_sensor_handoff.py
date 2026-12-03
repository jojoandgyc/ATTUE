from types import SimpleNamespace

import numpy as np
import pytest

from attue.live_sensor import LiveSensorHub, Person
from attue.unified_world import UnifiedWorld
from test_perception import MOUNT, target


def post(hub, cap, stamp, color_at, *, session=1, lost_from=None, generation=1):
    event = target(cap,stamp)
    t = event['target']
    t['session_id'] = session
    if lost_from is not None:
        t.update(detected=False,status='searching',bbox=None,last_seen_at=lost_from,
                 reason='no_real_detection',appearance_status='unknown')
        event['candidates'] = []
    hub.image(cap,stamp,generation,np.ones((2,2,3),np.uint8),color_exposure_s=color_at)
    hub.target(t,event['candidates'])


def test_metric_aging_in_delivery_cannot_replace_search_anchor(tmp_path):
    from unittest.mock import patch
    from attue.live_sensor import SensorBatch
    from attue.unified_session import UnifiedNavigation
    from test_unified_execution import Axle

    now = [9.9]
    clock = lambda: now[0]
    hub = LiveSensorHub(MOUNT, clock, ir_stop_enabled=False)
    hub._epoch(1)
    hub.operator(None)
    events = []
    nav = UnifiedNavigation(hub, MOUNT, SimpleNamespace(emit=lambda e, **r: events.append((e, r))),
                            tmp_path, wheel_model=Axle(), scene_archive=False, clock=clock)
    now[0] = 10.1
    post(hub, 372, 10., 10.)
    owner = hub.authority()[1]
    points = tuple(Person(cap, 1, depth_at, 10.11, owner, (3., 0.), "valid", (),
                          10.07, 10.10, rgb_exposure_s=rgb_at)
                   for cap, depth_at, rgb_at in ((372, 10.01, 10.), (375, 10.10, 10.09)))
    # Both results left the worker on time. Only the second is still fresh
    # when the navigation thread consumes them; the first RGB has expired.
    now[0] = 11.205
    wheels = [(10. + n * .05, 0., 0., True) for n in range(25)]
    batch = SensorBatch((), points, (), wheels)
    with patch.object(nav.frontend, "poll", return_value=batch), \
         patch.object(nav.world, "observe", wraps=nav.world.observe) as observe:
        nav.step()
    assert [call.args[0].cap for call in observe.call_args_list] == [375]
    assert nav.world.metric_owner == owner
    assert [r["cap"] for e, r in events if e == "attue_world_metric_expired"] == [372]


def test_map_metric_and_negative_frame_use_actual_rgb_exposures_across_skew():
    now = [9.9]
    hub = LiveSensorHub(MOUNT,lambda:now[0],ir_stop_enabled=False)
    hub.operator(None)
    now[0]=10.01
    post(hub,1,10.,10.004)
    owner,_,_=hub.map_observations()
    assert owner==(1,3,5)
    # Depth preceded RGB. Its original packet key is still 10.0 for legacy joins.
    hub.depth(10.,1,np.ones((2,2),np.uint16),dict(source_monotonic=10.,capture_generation=1,
              color_capture_monotonic=10.004,depth_capture_monotonic=10.,
              color_device_us=10004000,depth_device_us=10000000,
              timestamp_source='color:global,depth:global',arrival_monotonic=10.009))
    assert hub.metric_capture_anchor(1,10.)==10.
    assert hub.metric_capture_anchor(1,10.,rgb_exposure=True)==10.004
    model = UnifiedWorld(SimpleNamespace(motion=lambda l,r:(0.,0.)))
    model.set_generation(1)
    model.update_wheels([(9.99,0.,0.,True),(10.01,0.,0.,True)])
    p = Person(1,1,10.,10.01,owner,(3.,0.),'valid',(),10.01,None)
    model.observe(p,seen_at=hub.metric_capture_anchor(1,10.,rgb_exposure=True))
    model.note_sighting(hub.visible_bearing(now[0]))
    now[0] = 10.11
    post(hub,2,10.1,10.102,lost_from=10.)
    owner,loss,_=hub.map_observations()
    assert owner is None
    assert (loss.anchor_s,loss.loss_s)==pytest.approx((10.004,10.102))
    g = model.goal(now[0],owner=owner,loss=loss)
    assert g is not None and g.mode=='search' and g.seen_at==10.004


def test_session_boundary_fences_old_owner_and_camera_rebind_drops_old_observations():
    now = [9.9]
    hub = LiveSensorHub(MOUNT,lambda:now[0],ir_stop_enabled=False)
    hub.operator(None)
    now[0]=10.01
    post(hub,1,10.,10.001)
    original=hub.map_motion_gate(now[0])[1]
    now[0]=10.11
    post(hub,2,10.1,10.102,lost_from=10.)
    assert hub.map_motion_gate(now[0])[1]==original
    now[0]=10.21
    post(hub,3,10.2,10.202,session=5)
    gen,floor,hazard=hub.map_motion_gate(now[0])
    assert gen==1 and hazard is None and 10.1<floor<10.2
    assert hub.map_observations()[:2]==((5,3,5),None)
    now[0]=10.3
    hub.operator('gesture_paused')
    assert hub.map_motion_gate(now[0])[1]==now[0]
    now[0]=10.4
    hub.operator(None)
    assert hub.map_motion_gate(now[0])[1]==now[0]
    hub.image(1,10.4,2,np.ones((2,2,3),np.uint8))
    assert hub.map_motion_gate(now[0])[0]==2
    assert hub.map_observations()[:2]==(None,None)


def test_provisional_edge_trial_cannot_replace_the_original_search_observation():
    now = [9.9]
    hub = LiveSensorHub(MOUNT, lambda: now[0], ir_stop_enabled=False)
    hub.operator(None)

    def publish(cap, stamp, *, box=None, seen=None, provisional=False, restored=False):
        row = target(cap, stamp)
        review = None
        if provisional:
            row['target']['provisional'] = True
            review = {'provisional': True, 'reason': 'trial_started'}
        if box:
            row['target']['bbox'] = row['candidates'][0]['bbox'] = box
        else:
            row['target'].update(detected=False, status='searching', bbox=None,
                                 last_seen_at=seen, reason='no_real_detection')
            row['candidates'] = []
        if restored:
            row['target'].update(binding=4, track_id=None, resume_search_origin=True,
                                 withdrawal_kind='unconfirmed', reason='candidate_unconfirmed')
        now[0] = stamp+.07
        hub.image(cap, stamp, 1, np.ones((2,2,3), np.uint8), color_exposure_s=stamp+.003)
        hub.target(row['target'], row['candidates'], reacquire=review)
        return hub.map_observations()[:2]

    owner, loss = publish(1, 10., box=(.08,.1,.3,.95))
    assert owner == (1,3,5) and loss is None
    _, original = publish(2, 10.1, seen=10.)
    assert original is not None and original.direction == 1
    owner, unchanged = publish(3, 10.2, box=(.01,.24,.09,.90), provisional=True)
    assert owner is None and unchanged == original
    assert hub.visible_bearing() is None
    _, refreshed = publish(4, 10.3, seen=10.2, provisional=True)
    assert refreshed.anchor == original.anchor and refreshed.direction == original.direction
    assert (refreshed.loss_cap, refreshed.loss_s) == (4, 10.303)
    _, recovered = publish(5, 10.4, seen=10., restored=True)
    assert recovered.anchor == original.anchor and recovered.loss_cap == 5
    owner, finished = publish(6, 10.5, box=(.10,.1,.36,.91))
    assert owner == original.identity and finished is None


@pytest.mark.parametrize('linked', (True, False))
def test_late_exact_edge_range_does_not_break_the_next_real_linked_bearing(linked):
    now = [9.9]
    hub = LiveSensorHub(MOUNT, lambda: now[0], ir_stop_enabled=False)
    hub.operator(None)
    now[0] = 10.
    post(hub, 1, 9.99, 9.99)
    edge = (.76,.24,.999,.96)

    def publish(cap, stamp, *, trial=False, predecessor=None):
        row = target(cap, stamp)
        row['target'].update(bbox=edge, provisional=trial, appearance_status='supported')
        row['candidates'][0].update(bbox=edge, previous_seen_at=predecessor, previous_bbox=edge)
        review = {'provisional':True, 'reason':'trial_started'}
        if not trial:
            row['target']['review_origin_until'] = 16.
            review = dict(provisional=False, reason='supported_committed',
                          committed_review=dict(track_id=5, deadline=16., ambiguous_return=False,
                                                discontinuous_reacquisition=True, negative_count=0, mature=False),
                          learning_review=dict(binding=3, track_id=5, reason='reacquisition_learning_pending',
                                               positive_count=0))
        now[0] = stamp+.12
        hub.image(cap, stamp, 1, np.ones((2,2,3), np.uint8))
        hub.target(row['target'], row['candidates'], reacquire=review)

    publish(2, 10.85, trial=True)
    publish(3, 11., predecessor=10.85)
    assert hub.visible_bearing() is None
    assert hub.authority()[1] is None
    publish(4, 11.14, predecessor=11. if linked else 11.01)
    bearing = hub.visible_bearing()
    if linked:
        assert bearing.continuous_edge and bearing.cap == 4 and bearing.error_ratio > 0
        assert bearing.exposure_s == 11.14
        assert hub.authority()[1] is None
        now[0] = 11.33
        post(hub, 5, 11.29, 11.29, lost_from=11.14)
        _, loss, _ = hub.map_observations()
        assert loss is not None and loss.anchor_cap == 4 and loss.direction == -1
    else:
        assert bearing is None


def test_all_unknown_near_grid_can_be_real_far_depth_or_missing_physical_input():
    from attue.unified_session import UnifiedNavigation
    unknown = np.full((3,5), -1, np.int8)
    d = np.zeros((3,5),np.uint16)
    packet = SimpleNamespace(prepared_layers=(unknown,None,None,None),depth_mm=d)
    assert not UnifiedNavigation._has_source_depth(packet)
    d[-1,-1]=65535
    assert not UnifiedNavigation._has_source_depth(packet)
    d[0,0]=9000
    assert UnifiedNavigation._has_source_depth(packet)
    raw_missing = SimpleNamespace(prepared_layers=(np.zeros((2,2),np.int8),None,None,None))
    assert UnifiedNavigation._has_source_depth(raw_missing)


def test_saturated_depth_consumer_does_not_delay_pose_or_goal_publication(tmp_path):
    import threading
    from unittest.mock import Mock, patch
    from attue.live_sensor import SensorBatch
    from attue.perception import GRID_SHAPE
    from attue.unified_session import UnifiedNavigation
    from test_unified_execution import Axle

    now = [9.9]
    hub = LiveSensorHub(MOUNT, lambda:now[0], ir_stop_enabled=False)
    hub._epoch(1)
    hub.operator(None)
    log = SimpleNamespace(emit=lambda *a, **kw:None)
    nav = UnifiedNavigation(hub,MOUNT,log,tmp_path,wheel_model=Axle(),
                            scene_archive=False,clock=lambda:now[0])
    now[0]=10.
    post(hub,1,10.,10.)
    owner,_,_ = hub.map_observations()
    person = Person(1,1,10.,10.,owner,(4.,0.),'valid',(),10.,10.,rgb_exposure_s=10.)
    grid = np.zeros(GRID_SHAPE,np.int8)
    packet = SimpleNamespace(cap=1,camera_generation=1,depth_exposure_s=10.,
                             prepared_layers=(grid,grid,np.zeros_like(grid,bool),None))
    blocked,release=threading.Event(),threading.Event()
    def store_depth(*args,**kw):
        blocked.set()
        return release.wait(3.)
    def tick(people=()):
        nav.feedback(dict(timestamp=now[0],left_rpm=50.,right_rpm=50.))
        batch=SensorBatch((),people,(),hub.take_motion()[1])
        with patch.object(nav.frontend,"poll",return_value=batch):
            nav.step()
    goal_in = Mock()
    with patch.object(nav.routes,'submit_map',side_effect=store_depth), patch.object(nav.routes,'submit',goal_in):
        tick((person,))
        thread=threading.Thread(target=nav.frontend.on_prepared_grid,args=(packet,))
        thread.start()
        try:
            assert blocked.wait(2.)
            now[0]+=.12
            tick()
            calls=goal_in.call_args_list
            assert len(calls)==2 and all(c.args[1] is None for c in calls)
            assert [c.args[0].cap for c in calls]==[1,1]
            assert calls[1].kwargs['pose'].x-calls[0].kwargs['pose'].x > .04
            now[0]+=.05
            post(hub,2,now[0],now[0])
            person=Person(2,1,now[0],now[0],owner,(4.,.4),'valid',(),now[0],now[0],
                          rgb_exposure_s=now[0])
            tick((person,))
            assert goal_in.call_args.args[0].cap==2 and not release.is_set()
        finally:
            release.set()
            thread.join(1.)
            assert not thread.is_alive()


def test_loss_and_range_pending_keep_original_world_direction_through_navigation_step(tmp_path):
    from unittest.mock import patch
    from attue.live_sensor import SensorBatch
    from attue.unified_session import UnifiedNavigation
    from test_unified_execution import Axle

    now = [9.8]
    events = []
    hub = LiveSensorHub(MOUNT, lambda: now[0], ir_stop_enabled=False)
    hub.operator(None)
    hub._epoch(1)
    nav = UnifiedNavigation(hub, MOUNT, SimpleNamespace(emit=lambda _, **k: events.append(k)), tmp_path,
                            wheel_model=Axle(), scene_archive=False, clock=lambda: now[0])
    owner, replacement = (1,3,5), (1,4,6)
    ticks = [9.9]

    def step(at, people=()):
        wheels = []
        while ticks[0] <= at:
            wheels.append((ticks[0],0.,0.,True))
            ticks[0] += .05
        now[0] = at
        with patch.object(nav.frontend, 'poll', return_value=SensorBatch((),people,(),wheels)):
            nav.step()
        return events[-1]

    def detection(cap, stamp, arrival, ident, box, provisional=False):
        event = target(cap, stamp)
        t, selected = event['target'], event['candidates'][0]
        t.update(binding=ident[1], track_id=ident[2], bbox=box, provisional=provisional)
        selected.update(track_id=ident[2], bbox=box)
        now[0] = arrival
        hub.image(cap,stamp,1,np.ones((2,2,3),np.uint8),color_exposure_s=stamp+.002)
        hub.target(t,[selected],reacquire={'provisional':provisional})

    detection(1,10.,10.06,owner,(.50,.10,.76,.9))
    p = Person(1,1,10.,10.06,owner,(3.,-.1),'valid',(),10.04,None,rgb_exposure_s=10.002)
    assert step(10.06,(p,))['mode']=='follow'
    detection(2,10.2,10.66,owner,(.77,.02,1.,.95))
    assert step(10.66)['evidence_kind']=='visible_bearing'
    now[0] = 10.78
    post(hub,3,10.7,10.704,lost_from=10.2)
    s = step(10.78)
    assert s['mode']=='search' and s['direction']==-1 and s['last_seen']==pytest.approx(10.202)
    assert s['evidence_at']==10.704
    # The provisional person at left supplies no metric distance. The world
    # retains the turn toward the last measured person at right.
    detection(4,10.9,11.,replacement,(.08,.08,.32,.90),True)
    trial = step(11.)
    assert trial['owner']==owner and trial['station_xy']==trial['pose'][:2]
    assert trial['direction']==-1 and trial['evidence_kind']=='candidate_pending'
    assert trial['last_seen']==s['last_seen'] and trial['target_xy']==s['target_xy']
    assert step(11.15)['valid_until']==trial['valid_until']
    assert step(12.2)['mode'] is None
    detection(5,12.21,12.3,replacement,(.10,.08,.35,.90))
    assert step(12.3)['evidence_kind']=='range_pending'
    acquired = Person(5,1,12.21,12.32,replacement,(2.6,.5),'valid',(),12.3,None,rgb_exposure_s=12.212)
    g = step(12.32,(acquired,))
    assert g['owner']==replacement and g['mode']=='follow'
    # Direct handoff from tracking to a trial needs no intervening negative.
    detection(6,12.4,12.5,(1,5,7),(.77,.10,.95,.80),True)
    assert step(12.5)['direction']==1 and events[-1]['owner']==replacement
    hub.operator('gesture_paused')
    assert step(12.51)['mode'] is None
    hub.operator(None)
    assert step(12.52)['mode'] is None


def test_missing_rgb_and_withdrawn_binding_cannot_supply_a_world_search_heartbeat():
    now = [9.9]
    hub = LiveSensorHub(MOUNT, lambda:now[0], ir_stop_enabled=False)
    hub.operator(None)
    owner = (1,3,5)
    now[0] = 10.1
    post(hub,1,10.,10.001)
    now[0] = 10.3
    row = target(2,10.2)
    row['target'].update(status='searching', detected=False, last_seen_at=10., bbox=None,
                         reason='no_real_detection')
    hub.image(2,10.2,1,None)
    hub.target(row['target'],[])
    assert hub.map_navigation_inputs(owner)[1] is None

    now[0] = 10.4
    post(hub,3,10.31,10.31)
    now[0] = 10.5
    row = target(4,10.41)
    row['target'].update(status='searching',detected=False,last_seen_at=10.31,
                         binding=4,track_id=None,bbox=None,withdrawal_kind='contradiction')
    hub.image(4,10.41,1,np.ones((2,2),np.uint8))
    hub.target(row['target'],[])
    now[0] = 10.6
    post(hub,5,10.52,10.52,lost_from=10.31)
    assert hub.map_navigation_inputs(owner)[1] is None


@pytest.mark.parametrize('appearance', ('supported', 'unknown', 'uncertain'))
def test_linked_provisional_boxes_steer_until_the_selector_withdraws_the_trial(appearance):
    clock = [9.]
    hub = LiveSensorHub(MOUNT, lambda: clock[0], ir_stop_enabled=False)
    hub.operator(None)
    owner = (1,3,5)
    world = UnifiedWorld(SimpleNamespace(motion=lambda *_: (0.,0.)))
    world.set_generation(1)
    boxes = [(.65,.1,.95,.9), None, (.20,.1,.49,.9), (.17,.1,.47,.9), None, None]
    inputs = [
        {}, dict(reason='no_real_detection', last_seen_at=10.),
        dict(provisional=True), dict(provisional=True),
        dict(provisional=True,reason='no_real_detection',last_seen_at=10.3),
        dict(reason='candidate_unconfirmed', last_seen_at=10., binding=4, track_id=None,
             resume_search_origin=True,withdrawal_kind='unconfirmed'),
    ]
    goals = []
    for index, (box, fields) in enumerate(zip(boxes, inputs)):
        cap, stamp = index+1, 10.+index/10
        clock[0] = stamp+.04
        world.update_wheels([(stamp,0.,0.,True)])
        event = target(cap,stamp)
        t, c = event['target'], event['candidates'][0]
        t.update(fields,bbox=box,detected=bool(box),status='following' if box else 'searching')
        c.update(bbox=box)
        if index == 3:
            t['appearance_status'] = appearance
            c.update(previous_seen_at=10.2,previous_bbox=boxes[2])
        hub.image(cap, stamp, 1, np.ones((2,2),np.uint8))
        hub.target(t,[c] if box else [],reacquire={'provisional':t['provisional']})
        det, loss, _, bearing = hub.map_navigation_inputs(owner)
        if index == 0:
            assert world.observe(Person(1,1,10.,10.04,owner,(3.,-.2),'valid',(),10.04,None))
        if bearing:
            world.note_sighting(bearing)
        goals.append(world.goal(clock[0],owner=det,loss=loss,bearing=bearing))
        if index in (3,4):
            assert det is None and hub.visible_bearing() is None and loss.search_bearing.cap == 4
    assert [g.direction for g in goals[1:]] == [-1,-1,1,1,-1]
    assert all(g.identity==owner and g.seen_at==10. and g.target_xy==goals[0].target_xy for g in goals)


@pytest.mark.parametrize('condition', ('correction','crossing','ambiguous','jump','unknown_handoff'))
def test_unproven_candidate_keeps_previous_search_direction(condition):
    now = [9.]
    hub = LiveSensorHub(MOUNT,lambda:now[0],ir_stop_enabled=False)
    hub.operator(None)
    owner = (1,3,5)
    boxes = [(.50,.1,.72,.9),(.38,.1,.62,.9),(.26,.1,.49,.9),(.40,.1,.62,.9)]
    for cap, box in enumerate(boxes,1):
        stamp = 10.+cap*.1
        now[0] = stamp+.02
        row = target(cap,stamp)
        t,c = row['target'],row['candidates'][0]
        t.update(bbox=box,provisional=cap>1)
        c.update(bbox=box)
        if cap>1:
            c.update(previous_seen_at=10.+(cap-1)*.1,previous_bbox=boxes[cap-2])
            t['appearance_status'] = 'unknown'
        if cap==4 and condition=='jump':
            t['bbox']=c['bbox']=(.75,.1,.97,.9)
        if cap==4 and condition=='ambiguous':
            c['ambiguous']=True
        if cap>=2 and condition=='unknown_handoff':
            t.update(binding=4,track_id=6)
            c['track_id']=6
        hub.image(cap,stamp,1,np.ones((2,2),np.uint8))
        hub.target(t,[c],correction={'pending':cap==4 and condition=='correction'},
                   reacquire={'crossing_owner':{'held':cap==4 and condition=='crossing'}})
    det,loss,_,bearing=hub.map_navigation_inputs(owner)
    assert det is None and bearing is None and loss.evidence_kind=='candidate_pending'
    if condition=='unknown_handoff':
        assert loss.search_bearing is None and loss.direction==-1
    else:
        assert loss.search_bearing.cap==3 and loss.direction==1


@pytest.mark.parametrize('withdrawn', (False, True))
def test_final_same_capture_verdict_rechecks_early_geometry_against_its_original_predecessor(withdrawn):
    now = [9.]
    hub = LiveSensorHub(MOUNT,lambda:now[0],ir_stop_enabled=False)
    hub.operator(None)
    owner = (1,3,5)
    world = UnifiedWorld(SimpleNamespace(motion=lambda *_:(0.,0.)))
    world.set_generation(1)
    previous = None
    for cap, box in enumerate(((.50,.1,.66,.9),(.36,.1,.53,.9),(.24,.1,.40,.9)),1):
        stamp = 10.+cap/10
        now[0] = stamp+.03
        world.update_wheels([(stamp,0.,0.,True)])
        event = target(cap,stamp)
        t,c = event['target'],event['candidates'][0]
        t.update(bbox=box,provisional=cap>1)
        c.update(bbox=box)
        if previous:
            c.update(previous_seen_at=previous[0], previous_bbox=previous[1])
        hub.image(cap,stamp,1,np.ones((2,2),np.uint8))
        if cap==2:
            assert hub.target(t,[c],reacquire={'provisional':True},early_generation=1)
            _,early,_,_=hub.map_navigation_inputs(owner)
            assert early.direction==1 and early.search_bearing.cap==cap
            now[0]+=.03
        assert hub.target(t,[c],correction={'pending':withdrawn and cap==2},
                          reacquire={'provisional':t['provisional']})
        det,loss,_,bearing=hub.map_navigation_inputs(owner)
        if cap==1:
            assert world.observe(Person(1,1,stamp,now[0],owner,(3.,-.4),'valid',(),now[0],None))
        else:
            goal=world.goal(now[0],owner=det,loss=loss,bearing=bearing)
            assert goal.direction==(-1 if withdrawn else 1) and goal.station_xy==goal.pose[:2]
            if withdrawn:
                assert loss.search_bearing is None
            elif cap==2:
                assert loss.search_bearing==early.search_bearing and loss.loss_s==early.loss_s
            else:
                assert loss.search_bearing.cap==3
        previous = stamp,box


def test_early_nonprovisional_box_does_not_replace_finalized_anchor_before_correction():
    now = [9.]
    hub = LiveSensorHub(MOUNT,lambda:now[0],ir_stop_enabled=False)
    hub.operator(None)
    owner = (1,3,5)
    for cap,box in enumerate(((.50,.1,.66,.9),(.36,.1,.53,.9)),1):
        stamp = 10.+cap/10
        now[0] = stamp+.02
        row = target(cap,stamp)
        t,c = row['target'],row['candidates'][0]
        t['bbox']=c['bbox']=box
        hub.image(cap,stamp,1,np.ones((2,2),np.uint8))
        if cap==1:
            hub.target(t,[c])
            continue
        c.update(previous_seen_at=10.1,previous_bbox=(.50,.1,.66,.9))
        assert hub.target(t,[c],early_generation=1)
        _,early,_,bearing=hub.map_navigation_inputs(owner)
        assert early.search_bearing.cap==2 and early.anchor_cap==1 and bearing is None
        now[0]+=.04
        hub.target(t,[c],correction={'pending':True})
        _,final,_,bearing=hub.map_navigation_inputs(owner)
        assert final.direction==-1 and final.anchor_cap==1 and final.search_bearing is None and bearing is None


def test_centered_box_holds_and_next_miss_remembers_last_observed_side_between_polls():
    now = [9.]
    hub = LiveSensorHub(MOUNT,lambda:now[0],ir_stop_enabled=False)
    hub.operator(None)
    owner = (1,3,5)
    boxes = ((.50,.1,.66,.9),(.35,.1,.52,.9),(.42,.1,.58,.9))
    for cap,box in enumerate(boxes,1):
        stamp = 10.+cap/10
        now[0] = stamp+.02
        row = target(cap,stamp)
        t,c = row['target'],row['candidates'][0]
        t.update(bbox=box,provisional=cap>1)
        c.update(bbox=box)
        if cap>1:
            c.update(previous_seen_at=10.+(cap-1)/10,previous_bbox=boxes[cap-2])
        hub.image(cap,stamp,1,np.ones((2,2),np.uint8))
        hub.target(t,[c])
    assert hub.map_navigation_inputs(owner)[1].direction==0
    now[0]=10.42
    post(hub,4,10.4,10.4,lost_from=10.3)
    miss=hub.map_navigation_inputs(owner)[1]
    assert miss.search_bearing.cap==3 and miss.direction==1 and miss.anchor_cap==1
