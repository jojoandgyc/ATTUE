"""Build an offline 3D run report from measured point clouds, after device shutdown."""
import argparse
import base64
from collections import defaultdict
from dataclasses import asdict
import fcntl
import json
import math
import os
from pathlib import Path
import re
import sys
from zipfile import BadZipFile
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np

from .spatial_frames import compose_planar, inverse_planar
from .swept_geometry import MEASURED_BODY

HTML = "whole-run-3d.html"
PLY = "whole-run-point-cloud.ply"
ASSETS = Path(__file__).parent
TARGET_RGB = (255, 20, 147)


class TargetSample(NamedTuple):
    pose_index: int
    cap: int
    xyz: np.ndarray


def _rows(path, warnings=None):
    skipped = 0
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    try:
                        row = json.loads(line)
                        if not isinstance(row, dict):
                            raise ValueError("expected a JSON object")
                    except ValueError:
                        if warnings is None:
                            raise
                        skipped += 1
                        continue
                    yield row
    if skipped:
        warnings.append(f"{path.name} 有 {skipped} 条不完整记录，已跳过。")


def _read_xyz(folder, meta, *, allow_empty=False):
    name = meta["file"]
    if not re.fullmatch(r"global\.ply|segment-[0-9]+\.ply", name):
        raise ValueError(f"unexpected cloud filename: {name}")
    with (folder/name).open("rb") as stream:
        header = []
        for _ in range(48):
            line = stream.readline(1024).decode("ascii").strip()
            if line == "end_header":
                break
            header.append(line)
        else:
            raise ValueError(f"{name}: incomplete PLY header")
        n = int(meta["vertices"])
        expected = [f"element vertex {n}", "property float x", "property float y", "property float z"]
        if (header[:2] != ["ply", "format binary_little_endian 1.0"] or
                [x for x in header[2:] if not x.startswith("comment ")] != expected):
            raise ValueError(f"{name}: PLY format or count differs from status.json")
        points = np.fromfile(stream, dtype="<f4")
    if points.size != n*3 or (not n and not allow_empty) or not np.isfinite(points).all():
        raise ValueError(f"{name}: incomplete or invalid measured XYZ")
    return points.reshape(-1, 3)


def _load_segments(run, status):
    folder = run/"pointcloud"
    segments, errors = [], []
    if not status["segments"]:
        return segments, errors
    direct, bridges, scenes = defaultdict(list), defaultdict(dict), defaultdict(list)
    for row in _rows(folder/"axle_poses.jsonl", errors):
        direct[row["file"]].append(row)
    for row in _rows(folder/"bridges.jsonl", errors):
        bridges[row["file"]][tuple(row["new_epoch"])] = row["segment_from_epoch"]
    for row in _rows(run/"scenes"/"index.jsonl", errors):
        scenes[row["camera_generation"], row["epoch"]].append(row)

    for index, m in enumerate(status["segments"]):
        try:
            xyz = _read_xyz(folder, m, allow_empty=status.get("max_environment_height_m") is not None)
        except (OSError, ValueError, KeyError) as exc:
            errors.append(f'片段 {index+1} 读取失败（{exc}）')
            continue
        first, last = m["first_exposure"], m["last_exposure"]
        start_epoch, end_epoch = tuple(m["first_epoch"]), tuple(m["last_epoch"])
        tf = dict(bridges[m["file"]])
        # For older recordings the first exposure may exist only in the scene archive.
        anchor = m.get("first_epoch_pose")
        for row in scenes[start_epoch]:
            if row["cap"] == m["first_cap"] and row["depth_exposure_s"] == first:
                anchor = row["pose"]
                break
        if anchor is not None:
            tf[start_epoch] = inverse_planar(anchor)
        if end_epoch not in tf:
            for row in scenes[end_epoch]:
                if row["cap"] == m["last_cap"] and row["depth_exposure_s"] == last:
                    tf[end_epoch] = compose_planar(m["last_axle_pose"], inverse_planar(row["pose"]))
                    break
        aligned = sorted(((row, compose_planar(transform, row["pose"]))
                          for epoch, transform in tf.items() for row in scenes[epoch]
                          if first <= row["depth_exposure_s"] <= last),
                         key=lambda item: item[0]["depth_exposure_s"])
        # Keep actual sampling times internally, including across camera CAP counter resets.
        trail = {row["depth_exposure_s"]: [*pose, row["cap"]] for row, pose in aligned}
        for row in direct[m["file"]]:
            if first <= row["exposure"] <= last:
                trail[row["exposure"]] = [*row["pose"], row["cap"]]
        trail[first] = [0., 0., 0., m["first_cap"]]
        trail[last] = [*m["last_axle_pose"], m["last_cap"]]
        stamps = sorted(trail)
        # Long observation gaps have known endpoint poses but no recorded path in between.
        breaks = [i for i in range(1, len(stamps)) if stamps[i]-stamps[i-1] > 1.0]
        segments.append(dict(index=index, meta=m, xyz=xyz, scenes=aligned, trail_stamps=stamps,
                             trail=[trail[t] for t in stamps], breaks=breaks))
    return segments, errors


def _groups(run, segments, mount, wheel_model):
    from .cloud_report_alignment import link_segments, prepare_alignment
    if len(segments) > 1 and mount:
        prepare_alignment(run, segments, wheel_model)
    groups = []
    transform = (0., 0., 0.)
    for i, part in enumerate(segments):
        previous = segments[i-1] if i else None
        link = None
        if previous and mount and previous["index"]+1 == part["index"]:
            link = link_segments(run, previous, part, mount)
        if link is None:
            groups.append([])
            transform = (0., 0., 0.)
        else:
            transform = compose_planar(transform, link)
        groups[-1].append((part, transform))
    return groups


def _transform_xyz(xyz, transform):
    if transform == (0., 0., 0.):
        return xyz
    x, y, yaw = transform
    c, s = math.cos(yaw), math.sin(yaw)
    result = xyz.copy()
    result[:, :2] = xyz[:, :2] @ np.array([[c, s], [-s, c]]) + (x, y)
    return result


def _component(group):
    points, poses, breaks, targets = [], [], [], []
    for part, transform in group:
        points.append(_transform_xyz(part["xyz"], transform))
        if poses:
            breaks.append(len(poses))
        breaks.extend(len(poses)+i for i in part["breaks"])
        for stamp, p in zip(part["trail_stamps"], part["trail"]):
            measured = part.get("targets", {}).get(stamp)
            if measured is not None and len(measured):
                targets.append(TargetSample(len(poses), p[3], _transform_xyz(measured, transform)))
            poses.append([*compose_planar(transform, p[:3]), p[3]])
    return np.concatenate(points), poses, breaks, targets


def _encode_xyz(xyz):
    return base64.b64encode(xyz.astype("<f4", copy=False).tobytes()).decode("ascii")


def _grid_snapshots(run, group, warnings):
    """Attach the recorded current grid in axle coordinates at its exact depth exposure."""
    snapshots = []
    offset = 0
    for part, _ in group:
        indices = {stamp: offset+i for i, stamp in enumerate(part["trail_stamps"])}
        for row, _pose in part["scenes"]:
            cap = int(row["cap"])
            path = run/"scenes"/f"{int(row['camera_generation'])}-{cap}-cells.npz"
            if not path.is_file():
                continue
            try:
                with np.load(path, allow_pickle=False) as archive:
                    grid = archive["current"]
                origin = np.asarray(row["origin"], dtype=float)
                resolution = float(row["resolution"])
                if (origin.shape != (2,) or not np.isfinite(origin).all() or
                        not math.isfinite(resolution) or resolution <= 0 or grid.ndim != 2
                        or not 0 < grid.size <= 65536 or not np.isin(grid, [-1, 0, 1]).all()):
                    raise ValueError("invalid grid geometry or cell values")
                # Only observed cells need storage. A missing archive differs from an all-unknown grid.
                def encode(value):
                    return base64.b64encode(np.flatnonzero(grid == value).astype("<u2").tobytes()).decode("ascii")
                snapshots.append(dict(poseIndex=indices[row["depth_exposure_s"]], cap=cap,
                                      origin=origin.tolist(), resolution=resolution, cols=grid.shape[1],
                                      occupied=encode(1), free=encode(0)))
            except (ValueError, KeyError, OSError, EOFError, BadZipFile):
                warnings.append(f"CAP {cap} 的单帧栅格无法读取。")
        offset += len(part["trail_stamps"])
    return snapshots


def _write_ply(path, run_name, clouds, offsets, *, height_limit=None):
    # Extra component ID and reversible display offset let PLY viewers show all
    # the measurements without overlaying two unregistered local origins.
    palette = np.array([[.216,.455,.659], [.243,.667,.635], [.863,.761,.361], [.796,.455,.345]])
    count = sum(len(xyz) + sum(len(t.xyz) for t in targets) for xyz, targets in clouds)
    header = ["ply", "format binary_little_endian 1.0",
              f"comment ATTUE run {run_name}", "comment metres; X forward Y left Z up; environment RGB encodes relative height",
              "comment RGB 255 20 147 identifies measured follow-target samples accumulated over time"]
    if height_limit is not None:
        header.append(f"comment environment samples capped at {height_limit:.2f} m in vehicle Z before voxel fusion")
    if len(clouds)>1:
        header += ["comment DISCONNECTED components arranged for display only; subtract offset_x to recover local XYZ"]
    for i, offset in enumerate(offsets):
        header.append(f"comment component {i+1} offset_x {offset:.12g}")
    header += [f"element vertex {count}", "property float x", "property float y", "property float z",
               "property uchar red", "property uchar green", "property uchar blue", "property uint component", "end_header"]
    layout = np.dtype([("xyz","<f4",3),("rgb","u1",3),("component","<u4")])
    with path.open("wb") as output:
        output.write(("\n".join(header)+"\n").encode("ascii", errors="replace"))
        for i,((xyz, targets), offset) in enumerate(zip(clouds, offsets)):
            if len(xyz):
                rows = np.empty(len(xyz), dtype=layout)
                rows["xyz"] = xyz
                rows["xyz"][:, 0] += offset
                lo = math.floor(float(xyz[:,2].min())*10)/10
                hi = max(lo+.1, math.ceil(float(xyz[:,2].max())*10)/10)
                bins = np.clip((xyz[:,2]-lo)*3/(hi-lo), 0, 3)
                slot = np.minimum(bins.astype(int),2)
                frac = (bins-slot)[:,None]
                rows["rgb"] = np.rint(255*(palette[slot]*(1-frac) + palette[slot+1]*frac))
                rows["component"] = i+1
                rows.tofile(output)
            for sample in targets:
                person = np.empty(len(sample.xyz), dtype=layout)
                person["xyz"] = sample.xyz
                person["xyz"][:, 0] += offset
                person["rgb"] = TARGET_RGB
                person["component"] = i+1
                person.tofile(output)


def _build(run, stage, mount, body, wheel_model):
    folder = run/"pointcloud"
    status_file = folder/"status.json"
    status = json.loads(status_file.read_text()) if status_file.exists() else {"state":"unavailable","segments":[]}
    if status["state"] == "running":
        if not (run/"terminal.json").is_file():
            raise ValueError("点云记录仍未关闭，请在收尾完成后重新生成")
        # A recorder that timed out in close may still be replacing raw PLYs.
        # Show why this run has no finished snapshot rather than racing that writer.
        status = {"state":"unfinished", "segments":[], "error":"本轮结束时点云记录器尚未完成收尾"}
    parts, warnings = _load_segments(run, status)
    if parts and mount:
        from .report_target_cloud import extract_target_clouds
        extract_target_clouds(run, parts, mount)
    groups = _groups(run, parts, mount, wheel_model) if parts else []
    body = body or asdict(MEASURED_BODY)
    vehicle = dict(length=body["front"]+body["rear"], width=body["width"], height=1.25,
                   axle_from_rear=body["rear"], camera_x=mount.get("camera_x_m", 1.),
                   camera_y=mount.get("camera_y_m", 0.), camera_z=mount.get("camera_height_m", .93))
    report = dict(run=run.name, vehicle=vehicle, segments=[], wholeFile=PLY)
    height_limit = status.get("max_environment_height_m")
    if height_limit is not None:
        report["maxEnvironmentHeightM"] = height_limit
    observations, offsets = [], []
    for i, group in enumerate(groups, start=1):
        xyz, poses, breaks, targets = _component(group)
        x_layers = [sample.xyz[:,0] for sample in targets]
        if len(xyz):
            x_layers.append(xyz[:,0])
        else:
            # Keep the vehicle and its trajectory in a separate display region
            # even when the entire environment lies above the recording limit.
            x_layers.append(np.array([p[0] for p in poses]))
        xmin = min(float(xs.min()) for xs in x_layers)
        offset = 0. if i==1 else edge+2.-xmin
        edge = max(float(xs.max()) for xs in x_layers) + offset
        offsets.append(offset)
        observations.append((xyz, targets))
        filename = PLY
        if len(groups)>1:
            if len(group)==1 and not targets:
                filename = group[0][0]["meta"]["file"]
            else:
                filename = f"aligned-component-{i:04d}.ply"
                _write_ply(stage/filename, run.name, [(xyz, targets)], [0.], height_limit=height_limit)
        report["segments"].append(dict(label="整轮" if len(groups)==1 else f"独立片段 {i}/{len(groups)}",
            file=filename, displayOffsetX=offset,
            points=_encode_xyz(xyz),
            gridSnapshots=_grid_snapshots(run, group, warnings),
            targets=[dict(cap=t.cap, poseIndex=t.pose_index, count=len(t.xyz), points=_encode_xyz(t.xyz)) for t in targets],
            count=len(xyz), poses=poses, breaks=breaks, first=group[0][0]["meta"]["first_cap"],
            last=group[-1][0]["meta"]["last_cap"], voxel=max(p["meta"]["voxel_m"] for p,_ in group)))
    if groups:
        report["vehicleMesh"] = json.loads((ASSETS/"vehicle_mesh.json").read_text())
        count = sum(len(xyz) for xyz, _ in observations)
        frames = sum(len(samples) for _, samples in observations)
        note = f"本轮记录 {count:,} 个环境点。"
        if height_limit is not None:
            note += f"环境点按车体坐标限高 {height_limit:.2f} 米，人物点独立保存。"
        if frames:
            total = sum(len(t.xyz) for _, samples in observations for t in samples)
            note += f"另有 {frames} 帧、{total:,} 个人物采样点，亮粉色表示这些帧中跟随目标的实测深度。"
        else:
            note += "本轮没有可与跟随目标配对的深度采样。"
        if len(groups)>1:
            note += f"有 {len(groups)} 个独立坐标系。网页可逐段查看，整轮 PLY 将各段分区排列，区间距仅供展示。"
    else:
        note = "本轮未保存可用的深度点，无法重建三维场景。"
    if status.get("error"):
        warnings.append("点云记录异常："+str(status["error"]))
    report["note"] = " ".join([note, *warnings])
    _write_ply(stage/PLY, run.name, observations, offsets, height_limit=height_limit)
    template = (ASSETS/"pointcloud_report.html").read_text()
    token = "__REPORT_JSON__"
    if template.count(token) != 1:
        raise ValueError("invalid point cloud report template")
    data = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",",":")).replace("<",r"\u003c")
    (stage/HTML).write_text(template.replace(token, data), encoding="utf-8")


def _archived_wheel_model(settings):
    if not settings:
        return None
    from .legacy_runtime import selected_root
    # Reuse the same calibrated motion() as the recorder, without starting its runtime.
    sys.path.insert(0, str(selected_root(ASSETS.parent)))
    try:
        from continuous_follow.navigation_runtime import WheelModel
        return WheelModel(**settings)
    except (ImportError, TypeError, ValueError):
        return None
    finally:
        sys.path.pop(0)


def generate_report(run, *, mount=None, body=None, wheel_model=None):
    """Publish next to the original PLY files. The self-contained HTML is committed last."""
    run = Path(run).resolve(strict=True)
    if not run.is_dir():
        raise ValueError("run must be a directory")
    if mount is None:
        for row in _rows(run/"events.jsonl"):
            if row.get("event") == "attue_session_config":
                mount = row["config"].get("mount")
                body = body or row["config"].get("body_m")
                if wheel_model is None:
                    wheel_model = _archived_wheel_model(row["config"].get("wheel_model"))
                break
    folder = run/"pointcloud"
    folder.mkdir(exist_ok=True)
    # A manual retry and the automatic close can coincide on the same run.
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with TemporaryDirectory(prefix=".report-", dir=folder) as tmp:
            stage = Path(tmp)
            _build(run, stage, mount or {}, body, wheel_model)
            for ply in stage.glob("*.ply"):
                os.replace(ply, folder/ply.name)
            os.replace(stage/HTML, folder/HTML)
    finally:
        os.close(fd)
    return folder/HTML


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="completed ATTUE run directory")
    args = parser.parse_args()
    try:
        print(generate_report(args.run))
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"ATTUE point cloud: {exc}")
