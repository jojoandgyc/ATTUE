"""Offline target-layer checks using recorded event and registered PNG formats."""
import math

import cv2
import numpy as np
import pytest

from attue.report_target_cloud import extract_target_clouds
from test_perception import BBOX, H, W, MOUNT, binding, capture, jsonlines, target

CAP = 41
RGB_STAMP = 20.
DEPTH_STAMP = 20.001
POSE = (4., -3., math.pi/2)


def archive(tmp_path, *, other=False):
    folder = tmp_path/'scenes'
    folder.mkdir()
    color = capture(CAP, RGB_STAMP)
    person = target(CAP, RGB_STAMP)
    distance = dict(event='range', range=dict(
        session_id=1, binding=3, capture_id=CAP, roi_timestamp=RGB_STAMP,
        sampled_at=RGB_STAMP, distance_m=2., source_bbox=BBOX,
        longitudinal_qualified=True, longitudinal_reason='current_scalar_support'))
    events = [color, person, distance]
    if other:
        # This bystander overlaps only the right silhouette; its range is intentionally identical.
        person['candidates'].append(dict(track_id=29, bbox=[.80,.28,.90,.72], ambiguous=False))
    depth = np.full((H,W), 3900, dtype=np.uint16)
    depth[27:93,105:140] = 2000
    depth[36:41,96:99] = 2000  # Disconnected same-distance speck inside the selected box.
    image = folder/f'1-{CAP}-depth-mm.png'
    assert cv2.imwrite(str(image), depth)
    row = dict(cap=CAP, camera_generation=1, color_exposure_s=RGB_STAMP,
               depth_exposure_s=DEPTH_STAMP, binding=binding())
    return events, row, image


def recover(run, events, row):
    jsonlines(run/'events.jsonl', events)
    part = {'scenes':[(row, POSE)]}
    extract_target_clouds(run,[part],MOUNT)
    return part['targets']


def test_actual_surface_pixels_keep_depth_and_segment_pose_and_exclude_competitor(tmp_path):
    events, row, _ = archive(tmp_path, other=True)
    targets = recover(tmp_path, events, row)
    assert list(targets)==[DEPTH_STAMP]
    xyz = targets[DEPTH_STAMP]
    assert len(xyz) >= 8 and xyz.dtype == np.dtype('<f4')
    # At yaw +90 deg, with the calibrated camera 1 m forward, a measured 2 m
    # surface maps to local y=0. The 3.9 m background would land at y=1.9.
    np.testing.assert_allclose(xyz[:,1], 0., atol=1e-6)
    assert np.ptp(xyz[:,2]) > .5
    intr = row['binding']['intrinsics']
    u = intr['cx'] + intr['fx']*(xyz[:,0]-POSE[0])/2.
    v = intr['cy'] + intr['fy']*(MOUNT['camera_height_m']-xyz[:,2])/2.
    assert np.all((u >= 104.99) & (u <= 139.01) & (v >= 26.99) & (v <= 92.01))
    # The archived detector box is distorted RGB, while the depth endpoints
    # above live in registered pinhole geometry. Project into the detector domain.
    dist = row['binding']['distortion']
    coeff = np.array([dist[k] for k in ('k1','k2','p1','p2','k3','k4','k5','k6')])
    K = np.array([[intr['fx'],0.,intr['cx']], [0.,intr['fy'],intr['cy']], [0.,0.,1.]])
    optical = np.column_stack((xyz[:,0]-POSE[0], MOUNT['camera_height_m']-xyz[:,2], np.full(len(xyz),2.)))
    raw = cv2.projectPoints(optical, np.zeros(3), np.zeros(3), K, coeff)[0].reshape(-1,2)/[W,H]
    assert not np.any((raw[:,0] >= .80) & (raw[:,0] <= .90) & (raw[:,1] >= .28) & (raw[:,1] <= .72))
    # Prove that the overlap really contains eligible samples when no competing
    # person is present, avoiding a vacuous exclusion test.
    events[1]['candidates'].pop()
    all_selected = recover(tmp_path,events,row)[DEPTH_STAMP]
    assert len(all_selected) > len(xyz)


@pytest.mark.parametrize("fault",["camera_generation","rgb_exposure","depth_exposure","wrong_candidate",
                                 "conflicting_binding","range_binding","range_exposure","missing_range",
                                 "missing_depth","missing_capture","empty_scene"])
def test_missing_or_mismatched_provenance_does_not_label_a_person(tmp_path, fault):
    events, row, image = archive(tmp_path)
    if fault == "camera_generation":
        events[0]['camera_timing']['capture_generation'] = 2
    elif fault == "rgb_exposure":
        events[1]['target']['captured_at'] += .01
    elif fault == "depth_exposure":
        row['depth_exposure_s'] += .12
    elif fault == "wrong_candidate":
        events[1]['candidates'][0]['track_id'] = 18
    elif fault == "conflicting_binding":
        alternative = target(CAP, RGB_STAMP)
        alternative['target']['binding'] = 7
        events.append(alternative)
    elif fault == "range_binding":
        events[2]["range"]["binding"] = 7
    elif fault == "range_exposure":
        events[2]["range"]["sampled_at"] += .01
    elif fault == "missing_range":
        events.pop(2)
    elif fault == "missing_depth":
        image.unlink()
    elif fault == "missing_capture":
        events.pop(0)
    elif fault == "empty_scene":
        assert cv2.imwrite(str(image), np.zeros((H,W), np.uint16))
    assert recover(tmp_path,events,row) == {}
