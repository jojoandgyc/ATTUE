"""Offline contracts for registered geometry, target identity and per-CAP replay."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from attue import perception as p


H, W = 120, 160
MOUNT = {
    "schema": "gemini335.mount.v1", "model": "gemini335",
    "camera_x_m": 1.0, "camera_y_m": 0.0, "camera_height_m": 0.93,
    "pitch_down_deg": 0.0, "roll_indicator_deg": 0.0,
    "max_ground_height_m": 0.035, "max_ground_below_m": 0.08,
    "max_ground_depth_m": 4.0, "approximate": True,
}
BBOX = [0.56, 0.2, 0.9, 0.8]


def test_project_target_selects_the_same_real_pixel_for_ties_and_holes():
    geom = p.camera_geometry(binding(), (H, W))
    for shape in ((4, 6), (5, 7), (4, 7), (5, 6)):
        for mask_center in (False, True):
            supported = np.ones(shape, dtype=bool)
            if mask_center:
                supported[1:4, 1:5] = False
            ys, xs = np.nonzero(supported)
            i = np.argmin((xs-(shape[1]-1)/2)**2 + (ys-(shape[0]-1)/2)**2)
            result = p._project_target({}, geom, MOUNT, supported, 10, 20, 1.5, "test")
            assert result["torso_pixel_uv"] == [10+xs[i], 20+ys[i]]


def binding():
    # Raw depth and aligned color deliberately have different focal lengths.
    intr = {"fx": 102.0, "fy": 105.0, "cx": 79.0, "cy": 59.0, "width": W, "height": H}
    dist = dict(k1=0.011, k2=-0.019, k3=0.006, k4=0.002, k5=-0.001, k6=0.001,
                p1=0.001, p2=0.002, model="OBCameraDistortionModel.BROWN_CONRADY_K6", model_id=4)
    return {
        "schema": "continuous_follow.gemini_obstacle_preview_binding.v1",
        "model": "gemini335", "backend": "orbbec_sdk_v2",
        "device": {"usb_vid": 11205, "usb_pid": 2048, "serial": "test-camera",
                   "name": "Orbbec Gemini 335"},
        "depth_profile": {"width": W, "height": H, "fps": 30, "depth_unit": "mm"},
        "rgb_profile": {"width": W, "height": H, "source": "opened_sdk_profile", "shared": True},
        "registration": "sdk_depth_to_color", "alignment": "software",
        "pixel_domain": "gemini335_registered_rgb",
        "orientation": {"coordinate_space": "gemini335_registered_rgb", "rotation_deg": 0,
                        "color_mirrored": False, "depth_mirrored": False},
        "intrinsics": intr, "distortion": dist,
        "native_depth_binding": {"calibration_valid": True, "device": {"serial": "test-camera"},
                                 "intrinsics": dict(intr, fx=86.0),
                                 "color_intrinsics": intr, "color_distortion": dist},
        "range_semantics": "sdk_registered_depth_mm", "geometry_verified": False,
        "motion_authorized": False,
    }


def capture(cap, stamp, gen=1):
    return {"event": "capture", "capture_id": cap, "captured_at": stamp,
            "emitted_at": stamp + 0.04, "camera_timing": {
                "capture_generation": gen, "source_monotonic": stamp,
                "color_capture_monotonic": stamp, "color_device_us": round(stamp * 1e6)}}


def target(cap, stamp, *, ambiguous=False):
    return {
        "event": "target", "emitted_at": stamp + 0.08, "target": {
            "capture_id": cap, "captured_at": stamp, "last_seen_at": stamp,
            "session_id": 1, "binding": 3, "track_id": 5, "detected": True,
            "status": "following", "bbox": BBOX, "provisional": False,
            "appearance_status": "trusted", "reason": "track_continuity"},
        "candidates": [{"track_id": 5, "bbox": BBOX, "ambiguous": ambiguous, "confidence": 0.95}],
    }


def jsonlines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")


def snapshot(cap, stamp):
    return {"sampled_at": stamp, "analysis_at": stamp + 0.1, "target": None, "distance": None,
            "camera_binding": binding(), "registered_depth_source": {"capture_generation": 1,
            "sampled_at": stamp}, "report": {"depth_shape": [H, W], "ground_filter": {"mount": MOUNT}},
            "file": f"depth_{cap:06d}.png", "encoding": "uint16_png", "unit": "mm",
            "invalid_value": 0, "schema_version": 1, "dropped_before": 0}


class MixedTorsoTest(unittest.TestCase):
    def observe(self, torso, *, flank=2700, source='current_scalar_support', other=False):
        from unittest.mock import patch
        event=target(10,12.)
        if other:
            event['candidates'].append(dict(bbox=(.84,.56,.98,.91),track_id=8))
        ref=dict(session_id=1,binding=3,capture_id=10,roi_timestamp=12.,sampled_at=12.,
                 distance_m=1.6,source_bbox=BBOX,longitudinal_qualified=True,longitudinal_reason=source)
        side=np.full((40,14),flank,np.uint16)
        with patch.object(p,'_sample_raw_rect',side_effect=[(torso,90,33),(side,0,0),(side,0,0)]):
            return p.target_observation(torso,p.camera_geometry(binding(),(H,W)),MOUNT,event,ref)

    def test_coherent_nearer_layer_surrounded_by_far_background(self):
        torso=np.full((40,20),2600,np.uint16)
        torso[:,7:]=1600
        result=self.observe(torso)
        self.assertEqual(result['target_confidence'],'range_confirmed_foreground_component')
        self.assertIsNotNone(result['target_xy'])
        self.assertAlmostEqual(result['torso_z_m'],1.6)

    def test_scalar_range_is_not_authority_if_a_nearer_layer_wall_or_person_competes(self):
        torso=np.full((40,20),2600,np.uint16)
        torso[:,7:]=1600
        nearer=torso.copy()
        nearer[:,:7]=1150
        disconnected=torso.copy()
        disconnected[17:23,7:]=2600
        for cells,params in ((nearer,{}),(torso,dict(flank=1600)),
                             (torso,dict(other=True)),(torso,dict(source='selected_edge_layer')),
                             (disconnected,{})):
            with self.subTest(params=params,near=int(cells.min())):
                result=self.observe(cells,**params)
                self.assertIsNone(result['target_xy'])
                self.assertEqual(result['target_status'],'mixed_torso_depth')


def make_archive(run):
    folder = run / "obstacle_preview/depth_raw"
    folder.mkdir(parents=True)
    events, frames = [], []
    for cap in range(1, 6):
        stamp = float(10 + cap)
        events.append(capture(cap, stamp))
        # The target for CAP4 is from a different acquisition time.
        events.append(target(cap, stamp + (0.1 if cap == 4 else 0), ambiguous=cap == 2))
        if cap == 5:  # A valid target was seen, but no depth frame was saved.
            continue
        row = snapshot(cap, stamp)
        frames.append(row)
        depth = np.zeros((H, W), np.uint16)
        if cap != 3:
            depth[22:99, 88:148] = 1500
        assert cv2.imwrite(str(folder / row["file"]), depth)
    # Repeated reference to the same physical frame through the stopped-sample index.
    jsonlines(folder / "frames.jsonl", frames)
    jsonlines(folder / "stopped_frames.jsonl", [dict(frames[0], capture_generation=1)])
    stamp = 11.0
    events.extend([
        {"event": "range", "range": {"session_id": 1, "binding": 3, "capture_id": 1,
         "roi_timestamp": stamp, "sampled_at": stamp, "distance_m": 1.50,
         "source_bbox": BBOX, "longitudinal_qualified": True}},
        {"event": "feedback", "timestamp": stamp - 0.04, "emitted_at": stamp - 0.03,
         "left_rpm": 12.0, "right_rpm": 14.0, "wheel_feedback_accepted": True},
        {"event": "feedback", "timestamp": stamp + 0.01, "emitted_at": stamp + 0.02,
         "left_rpm": 80.0, "right_rpm": 90.0, "wheel_feedback_accepted": True},
    ])
    jsonlines(run / "events.jsonl", events)
    gray_dir = run / "vio_recording"
    gray_dir.mkdir()
    gray = np.arange(H // 2 * (W // 2), dtype=np.uint8).reshape(H // 2, W // 2)
    (gray_dir / "gray8.bin").write_bytes(gray.tobytes())
    fields = ["capture_frame_id", "camera_generation", "pair_monotonic_s", "color_device_us",
              "color_capture_monotonic", "timestamp_source", "source_width", "source_height",
              "width", "height", "offset", "bytes"]
    with (gray_dir / "gray_index.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(fields)
        out.writerow([1, 1, stamp, round(stamp * 1e6), stamp, "global", W, H, W // 2, H // 2, 0, gray.size])
    (gray_dir / "manifest.json").write_text(json.dumps({
        "schema": "gemini.vio.sidecar.v1", "state": "closed", "camera_generation": 1,
        "rgbd_calibration": binding()["native_depth_binding"],
        "full_color_intrinsics": binding()["intrinsics"]}), encoding="utf8")
    return gray


class GeometryTests(unittest.TestCase):
    def test_brown_k6_uses_registered_rgb_pixel_model(self):
        b = binding()
        geom = p.camera_geometry(b, (H, W))
        xyz = np.array([[0.6, -0.25, 1.0]], dtype=float)
        intr, d = b["intrinsics"], b["distortion"]
        k = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]])
        coeffs = np.array([d[key] for key in ("k1","k2","p1","p2","k3","k4","k5","k6")])
        projected, _ = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), k, coeffs)
        u, v = projected.ravel()
        np.testing.assert_allclose(p.optical_ray(u, v, geom), xyz[0,:2], atol=1e-5)
        np.testing.assert_allclose(p.to_base(np.array([0.6, -0.25, 1.0]), MOUNT),
                                   [2.0, -0.6, 1.18], atol=1e-6)

    def test_refuse_unregistered_or_wrong_shape(self):
        b = binding()
        with self.assertRaises(ValueError):
            p.camera_geometry(b, (H, W+1))
        b["pixel_domain"] = "native_depth_optical"
        with self.assertRaises(ValueError):
            p.camera_geometry(b, (H, W))

    def test_explicit_radial_range_cannot_be_used_as_registered_depth(self):
        b = binding()
        p.camera_geometry(b, (H, W))
        del b["range_semantics"]
        p.camera_geometry(b, (H, W))
        b["range_semantics"] = "radial_range_mm"
        with self.assertRaises(ValueError):
            p.camera_geometry(b, (H, W))

    def test_zero_depth_unknown_and_people_keep_collision_occupancy(self):
        b = binding()
        geom = p.camera_geometry(b, (H, W))
        depth = np.zeros((H, W), np.uint16)
        grid = p.make_grid(depth, geom, MOUNT, [])
        self.assertEqual(grid.dtype, np.int8)
        self.assertTrue((grid == -1).all())
        depth[22:98, 90:145] = 1500
        grid = p.make_grid(depth, geom, MOUNT, [BBOX])
        row, col = np.where(grid == 1)
        self.assertGreater(row.size, 0)
        x = p.X_MIN + (col + 0.5) * p.RESOLUTION
        y = p.Y_MIN + (row + 0.5) * p.RESOLUTION
        np.testing.assert_allclose(np.median(x), 2.5, atol=0.12)
        self.assertLess(np.median(y), -0.1)
        self.assertTrue(np.isin(grid, [-1,0,1]).all())
        # The image ends at this flat wall on the right. Rays cannot certify the far side.
        self.assertTrue(np.all(grid[:, int((3.0-p.X_MIN) / p.RESOLUTION):] == -1))
        # Missing measurements on the left and to the rear remain unknown.
        self.assertTrue(np.all(grid[int((0.25-p.Y_MIN) / p.RESOLUTION):, :] == -1))
        self.assertTrue(np.all(grid[:, :int((0.-p.X_MIN) / p.RESOLUTION)] == -1))


    def test_visible_floor_supports_free_space_ahead_only(self):
        b = binding()
        # Analytic flat floor in optical coordinates v downward, z forward, in metres.
        b["distortion"].update({k: 0.0 for k in ("k1","k2","k3","k4","k5","k6","p1","p2")})
        geom = p.camera_geometry(b, (H, W))
        depth = np.zeros((H, W), np.uint16)
        for v in range(60, H):
            z = MOUNT['camera_height_m'] * b['intrinsics']['fy'] / (v-b['intrinsics']['cy'])
            if z < 4:
                depth[v] = round(1000*z)
        grid = p.make_grid(depth, geom, MOUNT, [])
        self.assertTrue((grid == 0).any())
        self.assertFalse((grid == 1).any())
        # This unknown ground strip sits behind the front-mounted camera.
        self.assertTrue(np.all(grid[:, :int((MOUNT['camera_x_m']-p.X_MIN)/p.RESOLUTION)] == -1))


class TargetEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.geom = p.camera_geometry(binding(), (H, W))
        self.person = target(1, 10.0)
        self.depth = np.full((H, W), 1500, np.uint16)

    def test_mixed_person_and_wall_depth_is_unavailable(self):
        # Interleaved depths within the torso defeat estimates that sample only one pixel.
        self.depth[:,::2] = 5000
        point = p.target_observation(self.depth, self.geom, MOUNT, self.person)
        self.assertIsNone(point['target_xy'])
        self.assertTrue(point['target_status'])

    def test_raw_rgb_body_maps_to_undistorted_registered_pixels(self):
        b = binding()
        b["distortion"]["k1"] = 0.6
        geom = p.camera_geometry(b, (H, W))
        raw_box = [0.82, 0.22, 0.98, 0.80]
        self.person['target']['bbox'] = raw_box
        self.person['candidates'][0]['bbox'] = raw_box
        # Create ideal-plane depth independently: a small torso has valid distance
        # only where its projected raw RGB pixel belongs to the expected region.
        intr = b['intrinsics']
        k = np.array([[intr['fx'],0,intr['cx']],[0,intr['fy'],intr['cy']],[0,0,1]])
        d = b['distortion']
        coeffs = np.array([d[key] for key in ('k1','k2','p1','p2','k3','k4','k5','k6')])
        v,u = np.indices((H,W))
        points = np.column_stack(((u.ravel()-intr['cx'])/intr['fx'],
                                  (v.ravel()-intr['cy'])/intr['fy'], np.ones(u.size)))
        uv, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), k, coeffs)
        rx,ry = uv.reshape(H,W,2).transpose(2,0,1)
        self.depth[:] = 0
        self.depth[(rx>=137) & (rx<=150) & (ry>=40) & (ry<=71)] = 1500
        center_x = int((raw_box[0]+raw_box[2])*W/2)
        self.assertEqual(int(self.depth[54,center_x]), 0)
        ref = dict(session_id=1,binding=3,capture_id=1,roi_timestamp=10.,sampled_at=10.,
                   source_bbox=raw_box, longitudinal_qualified=True, distance_m=1.50)
        out = p.target_observation(self.depth, geom, MOUNT, self.person, ref)
        self.assertIsNotNone(out['target_xy'], out['target_status'])
        expected, _ = cv2.projectPoints(np.array([out['target_optical_xyz']],dtype=float),
                                        np.zeros(3),np.zeros(3),k,coeffs)
        self.assertGreaterEqual(expected[0,0,0],136)
        self.assertLessEqual(expected[0,0,0],151)

    def test_foreground_person_overlapping_bound_torso_is_ambiguous(self):
        self.person['candidates'].append({'track_id': 9, 'bbox': BBOX, 'ambiguous': False})
        point = p.target_observation(self.depth, self.geom, MOUNT, self.person)
        self.assertIsNone(point['target_xy'])

    def test_flat_wall_without_spatial_support_stays_unconfirmed(self):
        point = p.target_observation(self.depth, self.geom, MOUNT, self.person)
        self.assertIsNone(point['target_xy'])

    def test_range_disagreement_requires_matching_binding(self):
        # The actual nearer person stands against a farther wall.
        self.depth[:] = 4500
        self.depth[int(BBOX[1]*H):int(BBOX[3]*H), int(BBOX[0]*W):int(BBOX[2]*W)] = 1500
        reference = dict(session_id=1, binding=3, capture_id=1, roi_timestamp=10.0, sampled_at=10.0,
                         source_bbox=BBOX, longitudinal_qualified=True, distance_m=4.0)
        rejected = p.target_observation(self.depth, self.geom, MOUNT, self.person, reference)
        self.assertIsNone(rejected['target_xy'])
        other_person = p.target_observation(self.depth, self.geom, MOUNT, self.person,
                                            dict(reference, binding=8))
        self.assertIsNone(other_person['range_reference_m'])
        self.assertAlmostEqual(other_person['target_xy'][0], 2.5, places=4)

    def test_capture_id_time_reused_in_new_generation_stays_unbound(self):
        with tempfile.TemporaryDirectory() as name:
            run = Path(name)
            jsonlines(run / 'events.jsonl', [capture(1,10.,1), capture(1,10.,2), self.person])
            index = p.archive_events(run)
            self.assertEqual(len(index['captures']), 2)
            self.assertFalse(index['targets'])


class ArchiveReplayTests(unittest.TestCase):
    def test_rerun_replaces_only_previews_listed_in_previous_manifest(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            run, out = root / "sample", root / "export"
            make_archive(run)
            first = p.generate(run, out, caps=[1])
            self.assertEqual(first["previews"], ["cap_1.png"])
            self.assertTrue((out / "previews/cap_1.png").is_file())
            # This name looks like a generated CAP but was never in its manifest.
            owned = out / "previews/cap_88.png"
            self.assertTrue(cv2.imwrite(str(owned), np.full((8, 8), 77, np.uint8)))
            original = owned.read_bytes()
            p.generate(run, out, caps=[2])
            second = json.loads((out / "summary.json").read_text(encoding="utf8"))
            self.assertEqual(second["previews"], ["cap_2.png"])
            self.assertFalse((out / "previews/cap_1.png").exists())
            self.assertTrue((out / "previews/cap_2.png").is_file())
            self.assertEqual(owned.read_bytes(), original)

    def test_cli_keeps_identity_and_replay_epochs_separate(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            run, out = root / "sample", root / "export"
            make_archive(run)
            mount = root / "mount.json"
            mount.write_text(json.dumps(MOUNT), encoding="utf8")
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1")
            result = subprocess.run([sys.executable, "-B", "-m", "attue.perception", str(run),
                                     "--mount", str(mount), "--caps", "1", "--output", str(out)],
                                    cwd=Path(__file__).resolve().parents[1], env=env,
                                    text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with (out / "frames.csv").open(newline="",encoding="utf8") as f:
                rows = {int(r["capture_id"]): r for r in csv.DictReader(f)}
            self.assertEqual(set(rows), set(range(1,6)))
            self.assertAlmostEqual(float(rows[1]["wheel_left_rpm"]), 12.0)
            self.assertAlmostEqual(float(rows[1]["wheel_right_rpm"]), 14.0)
            self.assertAlmostEqual(float(rows[1]["wheel_age_ms"]), 40.0)
            self.assertEqual(rows[5]["grid_index"], "")
            self.assertEqual(rows[5]["target_x_m"], "")
            self.assertTrue(rows[5]["map_status"])
            self.assertNotEqual(rows[1]["gray_status"], rows[2]["gray_status"])
            # CAP2 was captured long after the most recent valid wheel measurement.
            self.assertEqual(rows[2]["wheel_left_rpm"], "")
            self.assertEqual(len(list((out / "previews").glob("*.png"))), 1)
            image = cv2.imread(str(out / "previews/cap_1.png"))
            self.assertIsNotNone(image)
            self.assertGreater(int(np.std(image)), 0)
            with (out / "summary.json").open() as f:
                self.assertIsInstance(json.load(f), dict)
            with np.load(out / "snapshots.npz", allow_pickle=False) as snapshot:
                grid = snapshot["grid"]
                identifiers = snapshot["capture_id"].tolist()
                self.assertCountEqual(identifiers, [1,2,3,4])
                self.assertEqual(grid.dtype, np.int8)
                self.assertTrue(np.isin(grid, [-1,0,1]).all())
                self.assertEqual(snapshot["target_xy"].shape, (4,2))
                self.assertGreater(float(snapshot["resolution"]), 0)
                xy = snapshot["target_xy"][identifiers.index(1)]
                self.assertTrue(np.all(np.isfinite(xy)))
                self.assertAlmostEqual(xy[0], 2.5, delta=0.15)
                self.assertLess(xy[1], 0)
                i = int(np.floor((xy[1]-float(snapshot["y_min"]))/float(snapshot["resolution"])))
                j = int(np.floor((xy[0]-float(snapshot["x_min"]))/float(snapshot["resolution"])))
                self.assertTrue((grid[identifiers.index(1),i-1:i+2,j-1:j+2] == 1).any())
                for cap in [2,3,4]:
                    self.assertTrue(np.isnan(snapshot["target_xy"][identifiers.index(cap)]).all(), cap)
                self.assertTrue((grid[identifiers.index(3)] == -1).all())


if __name__ == "__main__":
    unittest.main()
