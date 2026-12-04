"""15:37 real C0 boxes across the missed vision delivery, with no device I/O."""

from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from attue.legacy_runtime import selected_root
from attue.live_sensor import LiveSensorHub, _EDGE_CONTINUITY_S
from attue.person_continuity import DelayedPersonContinuation
from test_perception import MOUNT


SHAPE = (720, 1280, 3)
FILTER = dict(min_width=.05, min_height=.5625, min_area=.01,
              max_small_aspect_ratio=.8, small_box_max_fraction=.75)
TRACE = (
    (285, 10.050347845, (.302245569, .022308773, .426128960, .604526944), .904195),
    (291, 10.250725620, (.307784868, .022051197, .427517509, .596892802), .930567),
    (295, 10.384295338, (.314269090, .022124057, .433594513, .598892805), .911730),
    (303, 10.718277281, (.330620432, .027584669, .448871040, .612781270), .930567),
    (316, 11.219221654, (.342142725, .034726885, .455705309, .588771566), .907962),
    (322, 11.452999177, (.339106703, .031617652, .442204952, .590862868), .900427),
    (332, 11.853768666, (.346491051, .051566908, .454600143, .586681112), .892892),
    (337, 12.054124018, (.353337479, .059720696, .461780500, .584634484), .874055),
    (354, 12.788865194, (477.520874/1280, 34.206116/720, 617.434082/1280, 415.293335/720), .919265),
    (369, 13.356594064, (470.609619/1280, 35.661072/720, 600.050903/1280, 410.160522/720), .926800),
    (379, 13.723942154, (476.214081/1280, 50.086639/720, 606.956177/1280, 411.342529/720), .889125),
)


@pytest.fixture
def legacy(monkeypatch):
    monkeypatch.syspath_prepend(str(selected_root(Path(__file__).resolve().parents[1])))
    from continuous_follow.identity import TargetSessionManager
    from continuous_follow.person_continuity import PersonContinuityAdmission
    from continuous_follow.runtime import person_detections
    from continuous_follow.tracking import MotionTracker
    from continuous_follow.types import Candidate, TargetObservation

    return SimpleNamespace(manager=TargetSessionManager, admission=PersonContinuityAdmission,
                           filter=person_detections, tracker=MotionTracker,
                           Candidate=Candidate, TargetObservation=TargetObservation)


def _raw(box, score):
    return SimpleNamespace(class_id=0, score=score, bbox=tuple(
        value*axis for value, axis in zip(box, (1280, 720, 1280, 720))))


def _filter(legacy, rows):
    only, rejected = [], []
    qualified = legacy.filter(rows, SHAPE, diagnostics=rejected, observation_only=only, **FILTER)
    return qualified, only, rejected


def _hub():
    wall = [9.]
    hub = LiveSensorHub(MOUNT, clock=lambda: wall[0], ir_stop_enabled=False)
    hub.operator(None)
    return hub, wall


def _wrapped(hub, ordinary):
    return DelayedPersonContinuation(ordinary, lambda target, cap, at:
        hub.can_continue_confirmed_person(target, cap, at, 1), max_gap_s=_EDGE_CONTINUITY_S)


@pytest.mark.parametrize('extend', [False, True])
def test_recorded_cap354_gap_keeps_confirmed_mot_and_rgb_owner(legacy, extend):
    hub, wall = _hub()
    tracker = legacy.tracker(camera_hfov_deg=86.)
    manager = legacy.manager()
    manager.gallery.add_anchor((1., 0.))
    ordinary = legacy.admission(tracker.camera_hfov_deg)
    admission = _wrapped(hub, ordinary) if extend else ordinary
    candidates, target = (), None
    notes = {}
    for cap, stamp, box, score in TRACE:
        wall[0] = stamp+.42
        hub.image(cap, stamp, 1, np.ones((2, 2), np.uint8))
        observations, _, _, note = admission.select(*_filter(legacy, [_raw(box, score)]), target=target,
            candidates=candidates, capture_id=cap, captured_at=stamp, min_height=FILTER['min_height'])
        if cap <= 295:
            observations = [replace(row, embedding=(1., 0.)) for row in observations]
        if note['reason'] == 'delayed_supported_person_size_continuation':
            assert not legacy.tracker().update(observations, cap, stamp)
        candidates = tracker.update(observations, cap, stamp)
        target = manager.update(candidates, cap, stamp)
        if cap <= 295:
            assert manager.apply_embeddings(cap, {target.track_id: (1., 0.)}, now=stamp,
                                            learning_allowed={target.track_id: False})
        hub.target(target, [asdict(row) for row in candidates], manager.correction_diagnostics,
                   manager.reacquire_diagnostics)
        notes[cap] = note
        if not extend and cap == 354:
            assert not target.detected and target.reason == 'no_real_detection'
            assert hub.map_observations()[1].loss_cap == 354
            break
        assert target.detected and target.track_id == target.session_id == target.binding == 1
        assert not target.provisional and target.captured_at == target.last_seen_at == stamp
        assert hub.map_observations()[0] == (1, 1, 1)
    if extend:
        assert notes[354]['reason'] == 'delayed_supported_person_size_continuation'
        assert notes[354]['source_capture_id'] == 337 and notes[354]['gap_s'] == pytest.approx(.734741176)
        assert not notes[354]['learning_authorized']
        assert notes[369]['source_capture_id'] == 354 and notes[379]['source_capture_id'] == 369


@pytest.mark.parametrize('case', ['extra_person', 'overlapping_candidate', 'owner_released', 'paused',
                                 'new_camera', 'no_real_frame', 'expired', 'tiny', 'shifted'])
def test_delayed_path_preserves_owner_release_and_stranger_filter(legacy, case):
    hub, wall = _hub()
    cap, stamp, bbox, confidence = TRACE[7]
    new_cap, current, new_box, score = TRACE[8]
    target = legacy.TargetObservation(1, 1, cap, stamp, bbox, True, 'following', 1, stamp,
                                      appearance_status='supported', reason='track_continuity')
    owner = legacy.Candidate(1, bbox, confidence, cap, stamp, hits=70)
    wall[0] = stamp+.4
    hub.image(cap, stamp, 1, np.ones((2, 2), np.uint8))
    hub.target(target, [asdict(owner)])
    if case == 'expired':
        current = stamp+.751
    wall[0] = current+.4
    hub.image(new_cap, current, 2 if case == 'new_camera' else 1,
              None if case == 'no_real_frame' else np.ones((2, 2), np.uint8))
    rows = [_raw(new_box, score)]
    if case == 'extra_person':
        rows.append(_raw((.65, .1, .8, .8), .91))
    elif case == 'overlapping_candidate':
        rows.append(_raw((.38, .05, .49, .56), .91))
    elif case == 'owner_released':
        hub.target(replace(target, track_id=None, capture_id=new_cap, captured_at=current, bbox=None,
                           detected=False, status='searching', binding=2, withdrawal_kind='contradiction'), [])
    elif case == 'paused':
        hub.operator('gesture_paused')
    elif case == 'tiny':
        rows = [_raw((.42, .14, .48, .50), score)]
    elif case == 'shifted':
        rows = [_raw((.65, .05, .77, .58), score)]
    admission = _wrapped(hub, legacy.admission(86.))
    accepted, _, _, note = admission.select(*_filter(legacy, rows), target=target, candidates=(owner,),
        capture_id=new_cap, captured_at=current, min_height=FILTER['min_height'])
    assert not note['accepted'] and all(row.continuation_track_id is None for row in accepted)


# 19:54 run. The box at 376 ordinarily passes the filter after an 802 ms
# vision gap. The box at 385 is 403.03 pixels high, just below the 405 px floor.
TRIAL_TRACE = (
    (345, 11.937985595, (.396514654, .030170483, .511787701, .596964264), .9192646),
    (351, 12.138936047, (.389087677, .030189472, .502365303, .594963582), .9154972),
    (359, 12.6064832685, (.354511428, .015897157, .477061319, .584627024), .8815899),
    (376, 13.4080223545, (.313468790, .023070611, .422005558, .586613464), .8853573),
    (385, 13.775366133, (398.99588/1280, 20.760681/720, 538.247192/1280, 423.788696/720), .8928923),
)


@pytest.mark.parametrize('case', ['continue', 'expired', 'unseeded', 'lost', 'competitor', 'conflict',
                                  'rebound', 'skipped_capture', 'camera_reset', 'withdrawal', 'paused'])
def test_size_only_trial_uses_an_unbroken_bounded_chain(legacy, case):
    hub, wall = _hub()
    tracker = legacy.tracker(camera_hfov_deg=86.)
    manager = legacy.manager()
    manager.gallery.add_anchor((1., 0.))
    admission = _wrapped(hub, legacy.admission(86.))
    candidates, target = (), None
    for cap, stamp, box, score in TRIAL_TRACE[:-1]:
        wall[0] = stamp+.2
        hub.image(cap, stamp, 1, np.ones((2, 2), np.uint8))
        detections, _, _, _ = admission.select(*_filter(legacy, [_raw(box, score)]), target=target,
            candidates=candidates, capture_id=cap, captured_at=stamp, min_height=FILTER['min_height'])
        if cap <= 359:
            detections = [replace(row, embedding=(1., 0.)) for row in detections]
        candidates = tracker.update(detections, cap, stamp)
        target = manager.update(candidates, cap, stamp)
        if cap <= 359:
            manager.apply_embeddings(cap, {1: (1., 0.)}, now=stamp, learning_allowed={1: False})
        review = dict(manager.reacquire_diagnostics)
        if cap == 376 and case == 'conflict':
            review['lower_color_conflict_track_ids'] = [1]
        hub.target(target, [asdict(c) for c in candidates], manager.correction_diagnostics, review)
    assert target.detected and target.provisional and target.reason == 'track_continuity'
    assert (target.session_id, target.binding, target.track_id) == (1, 1, 1)
    if case == 'unseeded':
        admission = _wrapped(hub, legacy.admission(86.))
    if case == 'rebound':
        target = replace(target, binding=2)
    if case == 'skipped_capture':
        target = replace(target, capture_id=377)
    if case == 'withdrawal':
        target = replace(target, withdrawal_kind='contradiction')
    if case == 'paused':
        hub.operator('gesture_paused')
    cap, stamp, box, score = TRIAL_TRACE[-1]
    cutoff = target.captured_at + 1.2
    for step in range(5):
        wall[0] = stamp+.2
        hub.image(cap, stamp, 2 if case == 'camera_reset' else 1, np.ones((2, 2), np.uint8))
        rows = [_raw(box, score)]
        if case == 'competitor':
            rows.append(_raw((.31, .02, .47, .58), .91))
        if case == 'lost' and step == 0:
            rows = []
        admitted, _, _, note = admission.select(*_filter(legacy, rows), target=target,
            candidates=candidates, capture_id=cap, captured_at=stamp, min_height=FILTER['min_height'])
        if case not in ('continue','expired') or stamp > cutoff:
            assert not note['accepted'] and not any(d.continuation_track_id for d in admitted)
            if case == 'lost' and step == 0:
                cap, stamp = cap+1, stamp+.1
                continue
            break
        assert note['reason'] == 'provisional_owner_size_continuation'
        assert not note['identity_confirmed'] and not note['learning_authorized']
        assert admitted[0].continuation_track_id == 1
        assert not legacy.tracker().update(admitted, cap, stamp)
        candidates = tracker.update(admitted, cap, stamp)
        target = manager.update(candidates, cap, stamp)
        assert target.detected and target.provisional and target.last_seen_at == stamp
        assert not manager.gallery.trusted
        hub.target(target,[asdict(c) for c in candidates],manager.correction_diagnostics,manager.reacquire_diagnostics)
        if case == 'continue':
            break
        cap, stamp = cap+1, stamp+.30
    if case == 'expired':
        assert stamp > cutoff


def test_early_trial_owner_rechecks_later_verdict_for_same_exposure(legacy):
    hub, wall = _hub()
    box = (.3, .02, .43, .59)
    original = legacy.TargetObservation(1, 1, 1, 10., box, True, 'following', 1, 10.,
                                        appearance_status='supported', reason='track_continuity')
    first = legacy.Candidate(1, box, .9, 1, 10., hits=10)
    wall[0] = 10.08
    image = np.ones((2, 2), np.uint8)
    hub.image(1, 10., 1, image)
    hub.target(original, [asdict(first)])
    trial = replace(original, capture_id=2, captured_at=10.1, last_seen_at=10.1, provisional=True)
    latest = replace(first, capture_id=2, captured_at=10.1, previous_bbox=box, previous_seen_at=10.)
    wall[0] = 10.18
    hub.image(2, 10.1, 1, image)
    assert hub.target(trial, [asdict(latest)], early_generation=1)
    wall[0] = 10.26
    hub.image(3, 10.2, 1, image)
    assert hub.can_continue_confirmed_person(trial, 3, 10.2, 1)
    hub.target(trial, [asdict(latest)], correction={'pending': True})
    assert not hub.can_continue_confirmed_person(trial, 3, 10.2, 1)
