"""Contract tests for the offline runner; these never import device owners."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location('offline_action_replay', Path(__file__).parents[1] / 'scripts/replay_action_lifecycle.py')
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


@pytest.fixture
def archive(tmp_path):
    (tmp_path / 'scenes').mkdir()
    (tmp_path / 'vio_recording').mkdir()
    (tmp_path / 'vio_recording/imu.csv').write_text('arrival_monotonic_s\n')
    events = []
    for cap in (138, 139, 140):
        stamp = 100. + (cap - 138) / 30
        events += [dict(event='capture', capture_id=cap, captured_at=stamp, emitted_at=stamp+.02),
            dict(event='target', emitted_at=stamp+.08, target=dict(capture_id=cap, captured_at=stamp,
                detected=True, binding=1)),
            dict(event='range', emitted_at=stamp+.10, range=dict(capture_id=cap, sampled_at=stamp,
                roi_timestamp=stamp, longitudinal_qualified=True))]
    events += [dict(event='attue_session_config', config={}), dict(event='startup', controller={}),
        dict(event='camera_imu_calibration', calibration={})]
    (tmp_path / 'events.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in events))
    scenes = []
    for cap in (138, 140):
        scenes.append(dict(key=f'1-{cap}', cap=cap))
        for suffix in ('-gray.png', '-depth-mm.png'):
            (tmp_path / 'scenes' / (f'1-{cap}'+suffix)).write_bytes(b'placeholder, metadata-only test')
    (tmp_path / 'scenes/index.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in scenes))
    return tmp_path


def test_sparse_never_manufactures_missing_capture(archive):
    data = replay.load_recording(archive, 138, 140, 'sparse')
    assert data['aliases'] == {138: 138, 140: 140}
    assert [cap for _, kind, cap, _ in data['queue'] if kind == 'image'] == [138, 140]
    assert data['coverage']['skipped']['image_missing_archive'] == 1
    assert data['coverage']['skipped']['target_missing_image'] == 1
    assert data['targets'][138]['target']['captured_at'] == 100.
    assert all(cap != 139 for _, kind, cap, _ in data['queue'] if kind in ('target', 'range', 'depth'))


def test_causal_hold_is_explicit_separate_mode(archive):
    data = replay.load_recording(archive, 138, 140, 'causal-hold')
    assert data['mode'] == 'causal-hold'
    assert data['aliases'] == {138: 138, 139: 138, 140: 140}
    assert len([q for q in data['queue'] if q[1] == 'image']) == 3


def test_offset_changes_only_absolute_clock_fields():
    source = dict(capture_id=12, captured_at=100., last_seen_at=99., review_origin_until=0.,
        sampled_at=98., positive_max_gap_sec=1.25, nested=dict(first_seen_at=20., hits=3))
    got = replay._shift_clocks(source, 900.)
    assert got == dict(capture_id=12, captured_at=1000., last_seen_at=999., review_origin_until=0.,
        sampled_at=998., positive_max_gap_sec=1.25, nested=dict(first_seen_at=920., hits=3))
    assert source['captured_at'] == 100.


class Clock:
    def __init__(self):
        self.t = 10.

    def __call__(self):
        return self.t

    def sleep(self, duration):
        self.t += duration


def intent(left, right):
    return SimpleNamespace(left_rpm=left, right_rpm=right, capture_id=138, reason='fixture')


def test_feedback_has_nonzero_acceleration_and_deceleration():
    clock = Clock()
    motor = replay.RampMotor(.028, 100., 60., clock=clock, sleep=clock.sleep)
    sides = []
    motor.guard = lambda msg, **kw: sides.append(kw.get('pair_start', False))
    motor.write(intent(24, 24))
    first = motor.feedback()
    assert 0 < first['left_rpm'] < first['right_rpm'] < 24
    clock.sleep(.4)
    assert motor.feedback()['left_rpm'] == pytest.approx(24.)
    motor.write(intent(0, 0))
    after_stop = motor.feedback()['left_rpm']
    assert 0 < after_stop < 24
    clock.sleep(.5)
    assert motor.feedback()['left_rpm'] == pytest.approx(0.)
    assert sides == [True, False]
    assert motor.travel_rpm_s[0] > 0 and motor.travel_rpm_s[1] > 0


def test_second_side_guard_failure_retains_first_wheel_until_fallback_stop():
    clock = Clock()
    motor = replay.RampMotor(.028, 100., 60., clock=clock, sleep=clock.sleep)
    def guard(msg, **kw):
        if not kw.get('pair_start', False):
            raise RuntimeError('new_measured_obstacle')
    motor.guard = guard
    with pytest.raises(RuntimeError, match='new_measured_obstacle'):
        motor.write(intent(24, 24))
    assert motor.target == [0., 24.]
    assert motor.feedback()['right_rpm'] > 0
    assert motor.first_side_applied_but_second_cancelled == 1
    assert motor.writes == []
    motor.write(intent(0, 0))
    clock.sleep(.2)
    assert motor.feedback()['right_rpm'] == pytest.approx(0.)
    assert motor.writes[-1][1:3] == (0, 0)


def test_pair_start_guard_blocks_both_wheels():
    clock = Clock()
    motor = replay.RampMotor(clock=clock, sleep=clock.sleep)
    def guard(*args, **kwargs):
        raise RuntimeError('gesture_paused')
    motor.guard = guard
    with pytest.raises(RuntimeError, match='gesture_paused'):
        motor.write(intent(24, 24))
    assert motor.target == [0., 0.]
    assert motor.feedback()['left_rpm'] == 0.
    assert not any('accepted' in row[1] for row in motor.trace)
