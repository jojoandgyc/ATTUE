"""Regression tests for offline point-cloud coordinate registration."""
import json
import math

import cv2
import numpy as np
import pytest

from attue.cloud_report_alignment import _consensus, _wheel_link, link_segments, prepare_alignment
from attue.spatial_frames import compose_planar, inverse_planar
from test_live_graph import binding, MOUNT


class Wheels:
    max_rpm = 100.

    def motion(self, left, right):
        return (left + right) / 20., 0.


def segments():
    a = dict(file="global.ply", last_epoch=(1, 0), last_exposure=2., last_axle_pose=(1., 2., math.pi/2))
    b = dict(file="segment-0002.ply", first_epoch=(1, 1), first_exposure=2.8)
    return [{"meta": a, "scenes": []}, {"meta": b, "scenes": []}]


def test_two_ended_encoder_coverage_retains_sign_and_distance():
    a, b = [s["meta"] for s in segments()]
    rows = [(t/10, 10., 10., True) for t in range(19, 30)]
    def check(s):
        return _wheel_link(a, b, s, [r[0] for r in s], Wheels())
    assert check(rows) == pytest.approx((1., 2.8, math.pi/2))
    assert check(rows[:-2]) is None
    assert check(rows[3:]) is None
    assert check(rows[:3]+rows[7:]) is None
    assert check(rows[:4]+[(2.3, 10., 10., False)]+rows[5:]) is None
    assert check(rows[:4]+[(2.3, 300., 300., True)]+rows[5:]) is None


@pytest.mark.parametrize("event", [dict(event="attue_recovery",phase="quarantined",event_at=2.1),
                                   dict(event="attue_feedback_rejected",started_at=2.1)])
def test_unfinished_recovery_blocks_odometric_bridge(tmp_path, event):
    run = segments()
    rows = [dict(event="attue_feedback", sampled_at=t/10, left_rpm=10., right_rpm=10.,
                 published_to_navigation=True) for t in range(19,30)]
    rows.insert(3, event)
    (tmp_path/"events.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    prepare_alignment(tmp_path, run, Wheels())
    assert link_segments(tmp_path, *run, MOUNT) is None


def test_rollback_status_requires_verified_matching_sequences(tmp_path):
    before, after = segments()
    def feedback(t):
        return dict(event="attue_feedback", sampled_at=t, left_rpm=0., right_rpm=0.,
                    published_to_navigation=True)
    rows = [feedback(1.98), feedback(2.13),
            dict(event="attue_guarded_partial_recovery", phase="rollback_acknowledged", sequence=7, stopped_at=2.2),
            *[dict(event="attue_guarded_partial_stop_feedback", sampled_at=t, wire_sequence=s,
                   left_rpm=0., right_rpm=0.) for s,t in [(81,2.4), (83,2.6)]],
            dict(event="attue_guarded_partial_recovery", phase="standstill_verified", sequence=7, emitted_at=2.62,
                 zero_status_sequences=[81,83], retained_coast_samples=0),
            feedback(2.81)]
    def prep(r):
        a, b = segments()
        (tmp_path/"events.jsonl").write_text("".join(json.dumps(v)+"\n" for v in r))
        prepare_alignment(tmp_path,[a,b], Wheels())
        return link_segments(tmp_path,a,b,MOUNT)
    assert prep(rows) == pytest.approx(before["meta"]["last_axle_pose"])
    assert prep(rows[:5]+rows[6:]) is None
    rows[5]["zero_status_sequences"] = [71,73]
    assert prep(rows) is None


def test_uncertain_and_nonindependent_image_votes_preserve_frame_break():
    t = (0.,0.,0.)
    far = (1.,0.,1.)
    assert _consensus([(1,5,t),(2,5,t)]) is None
    assert _consensus([(1,5,t),(1,6,t)]) is None
    assert _consensus([(1,5,t),(2,6,t),(3,7,far),(4,8,far)]) is None
    assert _consensus([(1,5,t),(2,6,(.02,0.,.01))]) == pytest.approx((.01,0.,.005))


def test_only_exact_exposure_detector_masks_are_recovered(tmp_path):
    a,b=segments()
    a["scenes"]=[(dict(cap=11,camera_generation=1,color_exposure_s=1.99,person_boxes=None), (0,0,0))]
    row=dict(event="target", target=dict(capture_id=11, captured_at=1.91),
             candidates=[dict(bbox=[.2,.2,.3,.6])])
    def prep():
        (tmp_path/"events.jsonl").write_text(json.dumps(row)+"\n")
        prepare_alignment(tmp_path,[a,b])
        return a["scenes"][0][0]["person_boxes"]
    assert prep() is None
    row["target"]["captured_at"] = 1.99
    assert prep() == [[.2,.2,.3,.6]]


def test_full_image_and_depth_pipeline_registers_two_independent_views(tmp_path):
    a,b=segments()
    (tmp_path/"scenes").mkdir()
    h,w=240,320
    # Known fixed textured wall. All four exposures observe the same physical pose.
    texture=np.random.default_rng(37).integers(0,256,(h,w),dtype=np.uint8)
    depth=np.full((h,w),2800,np.uint16)
    for segment, epoch, caps, times, pose in [
            (a,0,[14,21],[1.5,2.0],(.8,-.1,.18)),
            (b,1,[34,45],[2.8,3.3],(0.,0.,0.))]:
        for cap,stamp in zip(caps,times):
            for suffix,img in [("gray",texture),("depth-mm",depth)]:
                assert cv2.imwrite(str(tmp_path/f"scenes/1-{cap}-{suffix}.png"),img)
            row=dict(cap=cap,camera_generation=1,epoch=epoch,binding=binding(w,h),color_exposure_s=stamp,
                     depth_exposure_s=stamp, person_boxes=[])
            segment["scenes"].append((row,pose))
    expected=compose_planar(a["scenes"][0][1],inverse_planar(b["scenes"][0][1]))
    assert link_segments(tmp_path,a,b,MOUNT)==pytest.approx(expected)
    b["scenes"][0][0]["person_boxes"]=None
    assert link_segments(tmp_path,a,b,MOUNT) is None
    b["scenes"][0][0]["person_boxes"]=[]
    b["meta"]["first_epoch"]=(2,0)
    assert link_segments(tmp_path,a,b,MOUNT) is None
