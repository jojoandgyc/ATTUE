"""Offline regressions for exact registered frames and delayed person observations."""
from collections import deque
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from attue import live_sensor
import test_live_sensor
from test_perception import BBOX, target


@pytest.fixture
def fixture():
    case = test_live_sensor.LiveSensorTest()
    case.setUp()
    return case


def sdk_camera(rows):
    return SimpleNamespace(_depth_lock=threading.Lock(), _depth_history=deque(rows),
                           _rgb_condition=threading.Condition(),
                           _frame_metadata=deque({"source_monotonic": stamp} for stamp, _ in rows))


def test_only_requested_pixels_borrowed_after_two_newer_frames(fixture):
    newer = np.zeros_like(fixture.depth)
    camera = sdk_camera([(10., fixture.depth), (10.03, newer), (10.06, newer)])
    matched, timing, status = live_sensor._registered_person_source(camera, 10.)
    assert status == "camera_exact" and timing["source_monotonic"] == 10.
    assert np.shares_memory(matched, fixture.depth)
    assert not matched.flags.writeable
    assert live_sensor._registered_person_source(camera, 10.000001)[2] == "source_miss"
    assert live_sensor._registered_person_source(camera, 9.9)[2] == "source_miss"


@pytest.mark.parametrize("cap,delay", [(372, .225), (378, .194), (391, .165)])
def test_latest_map_ticket_can_pass_target_but_person_still_reads_exact_source(fixture, cap, delay):
    hub = fixture.hub
    camera = sdk_camera([(10., fixture.depth), (10.07, np.zeros_like(fixture.depth))])
    def reader(gen, stamp):
        pixels, _, status = live_sensor._registered_person_source(camera, stamp)
        if pixels is not None:
            hub.depth(stamp, gen, pixels, fixture.clocks(stamp, gen))
    hub.set_registered_reader(reader)
    hub.image(cap, 10., 1, fixture.image)
    hub.registered(1, 10.)
    hub.image(cap+2, 10.07, 1, fixture.image)
    hub.registered(1, 10.07)
    assert hub.take_frame().cap == cap+2
    assert (1, 10.) not in hub.depths
    fixture.stamp = 10.+delay
    fixture.person(cap, 10.)
    measured, = hub.take_people(newest_one=True)
    assert measured.cap == cap and measured.status == "valid"
    assert measured.xy is not None and measured.depth_lookup == "camera_exact"
    assert measured.exposure_s == 10.0002 and measured.rgb_exposure_s == 10.
    assert hub.take_frame() is None
    assert hub.take_people(newest_one=True) == ()


def test_map_eviction_does_not_invalidate_pinned_person_or_late_range(fixture):
    hub = fixture.hub
    fixture.frame(372, 10.)
    fixture.person(372, 10.)
    for step in range(1, 28):
        fixture.frame(372+step, 10.+step*.03)
    assert (1, 10.) not in hub.images and (1, 10.) not in hub.depths
    fixture.stamp = 10.84
    hub.range(dict(capture_id=372, roi_timestamp=10., sampled_at=10., session_id=1,
                   binding=3, source_bbox=BBOX, longitudinal_qualified=True, distance_m=3.))
    person, = hub.take_people(newest_one=True)
    assert (person.status, person.xy, person.depth_lookup) == ("range_disagreement", None, "target_cache")
    assert person.rgb_exposure_s == 10. and person.range_received_s == 10.84


def test_future_pairs_do_not_bypass_original_generation_or_source_horizon(fixture):
    hub = fixture.hub
    hub.image(372, 10., 1, fixture.image)
    hub.registered(1, 10.)
    fixture.person(372, 10.)
    reader = Mock(side_effect=lambda *_: pytest.fail("obsolete exposure must not be fetched"))
    hub.set_registered_reader(reader)
    fixture.stamp = 12.5
    expired, = hub.take_people(newest_one=True)
    assert expired.xy is None and expired.depth_lookup == "source_expired"
    fixture.frame(400, fixture.stamp, gen=2)
    hub.registered(1, 10.)
    hub.depth(10., 1, fixture.depth, fixture.clocks(10., 1))
    assert not hub._person_inputs and hub.take_people(newest_one=True) == ()


def test_registration_after_detector_retries_missing_source_without_new_detection(fixture):
    hub = fixture.hub
    hub.image(1, 10., 1, fixture.image)
    camera_ready = False
    def reader(gen, stamp):
        if camera_ready:
            hub.depth(stamp, gen, fixture.depth, fixture.clocks(stamp, gen))
    hub.set_registered_reader(reader)
    fixture.person(1, 10.)
    initial, = hub.take_people(newest_one=True)
    assert initial.xy is None and initial.depth_lookup == "not_delivered"
    camera_ready = True
    hub.registered(1, 10.)
    assert hub.people_ready.is_set()
    recovered, = hub.take_people(newest_one=True)
    assert recovered.depth_lookup == "camera_exact" and recovered.xy is not None


@pytest.mark.parametrize("busy_lock, reason", [("_depth_lock", "depth_cache_busy"), ("_rgb_condition", "metadata_cache_busy")])
def test_locked_sdk_retries_once_on_next_publication_without_spinning(fixture, busy_lock, reason):
    hub = fixture.hub
    camera = sdk_camera([(10., fixture.depth)])
    # Use a plain lock so that thread reentrancy cannot mask contention.
    busy = threading.Lock()
    setattr(camera, busy_lock, busy)
    def reader(gen, stamp):
        pixels, _, status = live_sensor._registered_person_source(camera, stamp)
        if pixels is not None:
            hub.depth(stamp, gen, pixels, fixture.clocks(stamp, gen))
        return status
    observed = Mock(side_effect=reader)
    hub.set_registered_reader(None, person_reader=observed)
    hub.image(372, 10., 1, fixture.image)
    hub.registered(1, 10.)
    fixture.person(372, 10.)
    with busy:
        first, = hub.take_people(newest_one=True)
        assert first.depth_lookup == reason and first.xy is None
        assert not hub.people_ready.is_set()
    hub.registered(1, 10.03)
    assert hub.people_ready.is_set()
    second, = hub.take_people(newest_one=True)
    assert second.status == "valid" and second.xy is not None
    assert observed.call_count == 2
    hub.registered(1, 10.06)
    assert not hub.people_ready.is_set()


def test_retry_exhaustion_and_camera_rebind(fixture):
    hub = fixture.hub
    busy = Mock(return_value="metadata_cache_busy")
    hub.set_registered_reader(None, person_reader=busy)
    hub.image(372, 10., 1, fixture.image)
    hub.registered(1, 10.)
    fixture.person(372, 10.)
    for stamp in [10., 10.03, 10.06, 10.09]:
        hub.registered(1, stamp)
        hub.take_people(newest_one=True)
    assert busy.call_count == 2
    fixture.frame(1, 10.2, gen=2)
    hub.registered(1, 10.21)
    assert not hub._person_inputs and hub.take_people(newest_one=True) == ()


def test_rebind_during_sdk_read_discards_old_key(fixture):
    hub = fixture.hub
    def rebind(gen, stamp):
        fixture.frame(1, 10.31, gen=2)
        hub.depth(stamp, gen, fixture.depth, fixture.clocks(stamp, gen))
    hub.set_registered_reader(None, person_reader=rebind)
    hub.image(372, 10., 1, fixture.image)
    fixture.person(372, 10.)
    assert not hub.take_people(newest_one=True) and not hub._person_inputs


def test_real_pixel_projection_finishes_after_deadline_cannot_supply_world_or_trial(fixture):
    hub = fixture.hub
    fixture.frame(372, 10.)
    fixture.person(372, 10.)
    fixture.stamp = 11.14
    measure = live_sensor.target_observation
    def delayed(*args, **kwargs):
        result = measure(*args, **kwargs)
        assert result["target_xy"] is not None
        fixture.stamp = 11.21
        return result
    with patch.object(live_sensor, "target_observation", side_effect=delayed):
        stale, = hub.take_people(newest_one=True)
    assert stale.exposure_s == 10.0002 and stale.rgb_exposure_s == 10.
    assert stale.status == "metric_source_expired"
    assert stale.xy is None and stale.trial_xy is None and hub._map_trial_metric is None


def test_late_exact_read_cannot_override_edge_or_ambiguous_torso(fixture):
    hub = fixture.hub
    mask = np.full_like(fixture.depth, 2800)
    mask[:, ::2] = 1450
    hub.set_registered_reader(lambda gen, stamp: hub.depth(stamp, gen, mask, fixture.clocks(stamp, gen)))
    for cap, stamp, box in [(1, 10., BBOX), (2, 10.1, [.84,.2,1.,.9])]:
        fixture.stamp = stamp+.15
        hub.image(cap, stamp, 1, fixture.image)
        hub.registered(1, stamp)
        row = target(cap, stamp)
        row["target"]["bbox"] = row["candidates"][0]["bbox"] = box
        hub.target(row["target"], row["candidates"])
        person, = hub.take_people(newest_one=True)
        assert person.depth_lookup == "camera_exact" and person.xy is None
        assert person.status in {"mixed_torso_depth", "edge_identity_unconfirmed", "identity_withdrawn"}


def test_only_four_newest_detected_person_sources_are_retained(fixture):
    for cap in range(10):
        stamp = 10.+cap*.03
        fixture.frame(cap+1, stamp)
        fixture.person(cap+1, stamp)
    assert sorted(row[0] for row in fixture.hub._person_inputs.values()) == [7, 8, 9, 10]


@pytest.mark.parametrize("stage", ["source_read", "projection"])
@pytest.mark.parametrize("revision", ["binding", "range"])
def test_same_cap_revision_wins_during_metric_work(fixture, stage, revision):
    hub = fixture.hub
    cap, stamp = 372, 10.
    hub.image(cap, stamp, 1, fixture.image)
    fixture.person(cap, stamp)
    revised = []
    def revise():
        revised.append(True)
        if revision == "binding":
            row = target(cap, stamp)
            row["target"].update(binding=4, track_id=6)
            row["candidates"][0]["track_id"] = 6
            assert hub.target(row["target"], row["candidates"])
        else:
            hub.range(dict(capture_id=cap, roi_timestamp=stamp, sampled_at=stamp,
                           session_id=1, binding=3, source_bbox=BBOX,
                           longitudinal_qualified=True, distance_m=3.))
    def read(gen, at):
        hub.depth(at, gen, fixture.depth, fixture.clocks(at, gen))
        if stage == "source_read":
            revise()
        return "camera_exact"
    project = live_sensor.target_observation
    def project_and_revise(image, *args, **kwargs):
        result = project(image, *args, **kwargs)
        if image is not None and stage == "projection" and not revised:
            revise()
        return result

    hub.set_registered_reader(None, person_reader=read)
    fixture.stamp += .2
    with patch.object(live_sensor, "target_observation", side_effect=project_and_revise):
        first = hub.take_people(newest_one=True)
    assert revised == [True]
    if stage == "source_read" and revision == "range":
        # The source lookup takes its range snapshot after the revision.
        person, = first
    else:
        assert first == () and hub.people_ready.is_set()
        # Another detected exposure gets processed first; the pending revision survives.
        fixture.frame(373, 10.1)
        fixture.person(373, 10.1)
        newer, = hub.take_people(newest_one=True)
        assert newer.cap == 373 and hub.people_ready.is_set()
        person, = hub.take_people(newest_one=True)
    assert person.cap == cap and person.exposure_s == pytest.approx(stamp+.0002)
    if revision == "binding":
        assert person.identity == (1, 4, 6) and person.xy is not None
    else:
        assert person.status == "range_disagreement" and person.xy is None
    assert hub.take_people(newest_one=True) == ()
