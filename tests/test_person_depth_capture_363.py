"""Replay the 14:32 frame that lost its depth while newer map tickets arrived."""
import json
from pathlib import Path
from unittest.mock import Mock

import cv2
import pytest

from attue.live_frontend import LiveFrontend
from attue.live_sensor import LiveSensorHub, _registered_person_source
from test_person_depth_delivery import sdk_camera


def test_cap363_registered_pixels_reach_frontend_with_original_clocks():
    run = Path("/home/topeet/Desktop/ATTUE/runs/run_20261202_143241_3903af3b")
    scenes = run / "scenes"
    if not (scenes / "1-363-depth-mm.png").is_file():
        pytest.skip("14:32 CAP363 capture was not retained")
    with (scenes / "index.jsonl").open() as stream:
        scene = next(r for r in map(json.loads, stream) if r["cap"] == 363)
    registrations = []
    with (run / "events.jsonl").open() as stream:
        for row in map(json.loads, stream):
            if row["event"] == "attue_session_config":
                mount = row["config"]["mount"]
            elif row["event"] == "capture" and row["capture_id"] == 363:
                capture = row
            elif row["event"] == "camera_registered_pair":
                registrations.append(row)
            elif row["event"] == "target" and row["target"]["capture_id"] == 363:
                detection = row
            elif row["event"] == "range" and row["range"]["capture_id"] == 363:
                distance = row
                break
    stamp = capture["captured_at"]
    gen = scene["camera_generation"]
    pair = next(r for r in registrations if r["source_monotonic"] == stamp)
    pixels = cv2.imread(str(scenes / "1-363-depth-mm.png"), cv2.IMREAD_UNCHANGED)
    image = cv2.imread(str(scenes / "1-363-gray.png"), cv2.IMREAD_COLOR)
    camera = sdk_camera([(stamp, pixels)])
    camera._frame_metadata.clear()
    camera._frame_metadata.append(dict(capture["camera_timing"], capture_generation=gen,
                                       depth_device_us=pair["depth_device_us"],
                                       depth_capture_monotonic=scene["depth_exposure_s"]))
    now = capture["emitted_at"]
    hub = LiveSensorHub(mount, lambda: now, ir_stop_enabled=False)
    hub.calibration(scene["binding"])
    def read(generation, at):
        depth, timing, status = _registered_person_source(camera, at)
        if depth is not None:
            hub.depth(at, generation, depth, timing)
        return status
    hub.set_registered_reader(None, person_reader=read)
    hub.image(363, stamp, gen, image, color_exposure_s=scene["color_exposure_s"])
    passed = [r for r in registrations if r["source_monotonic"] >= stamp
              and r["registered_published_monotonic"] < detection["emitted_at"]]
    assert passed[0] is pair and passed[-1]["source_monotonic"] > stamp
    for r in passed:
        now = r["registered_published_monotonic"]
        hub.registered(gen, r["source_monotonic"])
    assert not hub.depths
    now = detection["emitted_at"]
    hub.target(detection["target"], detection["candidates"], detection["correction"], detection["reacquire"])
    now = distance["emitted_at"]
    hub.range(distance["range"])
    log = Mock()
    frontend = LiveFrontend(hub, mount, log, clock=lambda: now, newest_person_first=True)
    frontend._people()
    person, = frontend.take_people()
    assert (person.cap, person.status, person.depth_lookup) == (363, "valid", "camera_exact")
    assert person.xy == pytest.approx((3.55668, -1.13060), abs=.0001)
    assert person.exposure_s == scene["depth_exposure_s"]
    assert person.rgb_exposure_s == scene["color_exposure_s"]
    assert log.emit.call_args.kwargs["has_xy"] is True
