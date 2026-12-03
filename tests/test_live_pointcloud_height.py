import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from attue.live_pointcloud import LivePointCloud
from test_live_mapping import H, W, MOUNT, frame


def test_pitched_camera_keeps_a_low_object_in_the_same_image_row_as_a_high_return(tmp_path):
    depth = np.zeros((H, W), dtype=np.uint16)
    depth[72, 312], depth[72, 328] = 1000, 3000
    depth.setflags(write=False)
    packet = frame(7, np.zeros((H, W), dtype=np.uint8), depth)
    writer = LivePointCloud(tmp_path, dict(MOUNT, camera_height_m=.93, pitch_down_deg=5.))
    writer.start()
    try:
        assert writer.submit(packet, pose=(0., 0., 0.), epoch=(1, 0))
        assert writer.wait_idle()
    finally:
        assert writer.close()

    _, raw = (tmp_path/"global.ply").read_bytes().split(b"end_header\n", 1)
    xyz, = np.frombuffer(raw, "<f4").reshape(-1, 3)
    assert 1. < xyz[0] < 2. and 1.1 < xyz[2] < 1.4
    assert depth[72, 328] == 3000


def test_ceiling_cannot_claim_a_boundary_voxel_and_pose_survives_high_only_frame(tmp_path):
    # At 12 cm resolution the first two samples fall in exactly the same voxel.
    mixed = np.array([[2., 0., 1.401], [2., 0., 1.400], [3., .5, .20]])
    samples = [mixed, np.array([[2., 0., 2.3]]), np.empty((0, 3))]
    writer = LivePointCloud(tmp_path, {}, frame_interval_s=0.)
    with patch("attue.live_pointcloud._points", side_effect=samples):
        writer.start()
        try:
            for cap in range(1, 4):
                packet = SimpleNamespace(camera_generation=1, cap=cap, depth_exposure_s=float(cap), person_boxes=[])
                assert writer.submit(packet, pose=(float(cap - 1), 0., 0.), epoch=(1, 0))
                assert writer.wait_idle()
        finally:
            assert writer.close()

    status = json.loads((tmp_path/"status.json").read_text())
    segment, = status["segments"]
    assert status["max_environment_height_m"] == 1.40
    assert segment["frames"] == 2 and segment["last_cap"] == 2
    assert status["rejected_frames"] == 1 and status["last_rejection"]["cap"] == 3
    trail = [json.loads(line) for line in (tmp_path/"axle_poses.jsonl").read_text().splitlines()]
    assert [(p["cap"], p["pose"]) for p in trail] == [(1, [0., 0., 0.]), (2, [1., 0., 0.])]
    _, raw = (tmp_path/segment["file"]).read_bytes().split(b"end_header\n", 1)
    xyz = np.frombuffer(raw, "<f4").reshape(-1, 3)
    np.testing.assert_array_equal(xyz, mixed[1:].astype("<f4"))
