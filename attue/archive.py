"""Audit a recorded ATTUE input session without opening a device."""
import argparse
import csv
import json
import math
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def generation(value):
    number = float(value)
    if not number.is_integer() or number < 0:
        raise ValueError("invalid stream generation")
    return int(number)


@dataclass(frozen=True)
class Image:
    cap: int
    gen: int
    device: int
    host: float
    pair: float


def read_images(folder):
    images = []
    offset = 0
    for row in csv_rows(folder / "gray_index.csv"):
        w, h, sw, sh = (int(row[k]) for k in ("width", "height", "source_width", "source_height"))
        if min(w, h) <= 0 or (w, h) != ((sw+1)//2, (sh+1)//2):
            raise ValueError("invalid decimated image dimensions")
        if int(row["offset"]) != offset or int(row["bytes"]) != w*h:
            raise ValueError("gray index offset or frame length mismatch")
        image = Image(int(row["capture_frame_id"]), generation(row["camera_generation"]),
                      int(row["color_device_us"]), float(row["color_capture_monotonic"]),
                      float(row["pair_monotonic_s"]))
        if image.cap < 1 or image.device < 1:
            raise ValueError("invalid gray device timestamp or capture ID")
        images.append(image)
        offset += w*h
    if (folder / "gray8.bin").stat().st_size != offset:
        raise ValueError("gray file size differs from index")
    return images, offset


def read_imu_epochs(path, max_gap):
    """Partition both sensors at provider/camera changes, device resets and gaps."""
    epochs, current = [], {}
    key = None
    counts, switches = Counter(), Counter()
    previous_source = {}
    for row in csv_rows(path):
        kind = row["kind"]
        if kind not in ("accel", "gyro"):
            raise ValueError("unknown IMU kind")
        if not all(math.isfinite(float(row[k])) for k in ("x", "y", "z")):
            raise ValueError("non-finite IMU vector")
        device, host = int(row["device_us"]), float(row["capture_monotonic_s"])
        if device < 1:
            raise ValueError("invalid IMU device timestamp")
        new_key = generation(row["camera_generation"]), generation(row["provider_generation"])
        samples = current.get(kind, [])
        if new_key != key or (samples and not 0 < device - samples[-1][0] <= max_gap):
            if current:
                epochs.append((key, current))
            key, current = new_key, {}
        current.setdefault(kind, []).append((device, host))
        source = row["clock_source"]
        if new_key == previous_source.get(kind, (None,))[0] and source != previous_source[kind][1]:
            switches[kind] += 1
        previous_source[kind] = new_key, source
        counts[kind] += 1
    if current:
        epochs.append((key, current))
    return epochs, counts, switches


def percentiles(values):
    if not values:
        return {"n": 0, "p50": None, "p95": None, "max": None}
    values = sorted(values)
    def quantile(fraction):
        x = (len(values)-1)*fraction
        i = int(x)
        return values[i] + (x-i)*(values[min(i+1, len(values)-1)]-values[i])
    return dict(n=len(values), p50=quantile(.5), p95=quantile(.95), max=values[-1])


def pair_images(images, epochs, max_image_gap):
    """Use device times for coverage. Host interpolation error is diagnostic."""
    by_gen = defaultdict(list)
    for index, image in enumerate(images):
        by_gen[image.gen].append((image.device, index))
    for entries in by_gen.values():
        entries.sort()

    assigned, ambiguous = {}, set()
    for epoch_id, ((gen, provider), streams) in enumerate(epochs):
        if min(len(streams.get(k, [])) for k in ("accel", "gyro")) < 2:
            continue
        times = {k: [s[0] for s in v] for k,v in streams.items()}
        lo = max(t[0] for t in times.values())
        hi = min(t[-1] for t in times.values())
        entries = by_gen[gen]
        a, b = bisect_left(entries, (lo, -1)), bisect_right(entries, (hi, len(images)))
        for t, i in entries[a:b]:
            if i in assigned:
                ambiguous.add(i)
                continue
            residuals = {}
            for k, samples in streams.items():
                j = min(bisect_right(times[k], t), len(samples)-1)
                (d0, h0), (d1, h1) = samples[j-1:j+1]
                h = h0 + (t-d0)/(d1-d0)*(h1-h0)
                if math.isfinite(h) and math.isfinite(images[i].host):
                    residuals[k] = abs(h-images[i].host)*1000
            assigned[i] = (epoch_id, provider, residuals)
    for i in ambiguous:
        del assigned[i]
    diagnostics = {k: percentiles([r[k] for _,_,r in assigned.values() if k in r])
                   for k in ("accel", "gyro")}
    segments = []
    prev = -2
    for i in sorted(assigned):
        im = images[i]
        contiguous = (i == prev+1 and assigned[i][0] == assigned[prev][0]
                      and images[prev].cap < im.cap
                      and 0 < im.device-images[prev].device <= max_image_gap)
        if not contiguous:
            segments.append(dict(camera_generation=im.gen, provider_generation=assigned[i][1],
                                 first_index_row=i+1, first_capture_id=im.cap,
                                 first_device_us=im.device, frames=0))
        seg = segments[-1]
        seg.update(last_index_row=i+1, last_capture_id=im.cap, last_device_us=im.device)
        seg["frames"] += 1
        prev = i
    return dict(bracketed_frames=len(assigned), ambiguous_frames=len(ambiguous),
                imu_device_epochs=len(epochs), segments=segments, host_residual_ms=diagnostics)


def registered_depth(run, images):
    folder = run / "obstacle_preview/depth_raw"
    by_gen = defaultdict(list)
    for i, im in enumerate(images):
        if math.isfinite(im.pair):
            by_gen[im.gen].append((im.pair, i))
    for group in by_gen.values():
        group.sort()
    unique, duplicates = {}, 0
    for name in ("frames.jsonl", "stopped_frames.jsonl"):
        path = folder / name
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("unit") != "mm" or row.get("encoding") != "uint16_png":
                    raise ValueError("unrecognized recorded depth units or encoding")
                binding = row.get("camera_binding") or {}
                if binding.get("registration") != "sdk_depth_to_color":
                    raise ValueError("missing registered depth binding")
                source = row.get("registered_depth_source", row)
                gen, timestamp = generation(source["capture_generation"]), float(source["sampled_at"])
                file = row["file"]
                if not math.isfinite(timestamp) or Path(file).name != file or not (folder/file).is_file():
                    raise ValueError("invalid depth sample or missing recorded PNG")
                key = gen, timestamp
                if key in unique:
                    if unique[key] != file:
                        raise ValueError("conflicting depth files for one sample")
                    duplicates += 1
                unique[key] = file
    matches = []
    ambiguous = 0
    for (gen, timestamp), file in sorted(unique.items()):
        group = by_gen[gen]
        a = bisect_left(group, (timestamp-1e-6, -1))
        b = bisect_right(group, (timestamp+1e-6, len(images)))
        if b-a == 1:
            im = images[group[a][1]]
            matches.append(dict(camera_generation=gen, capture_id=im.cap, pair_monotonic_s=im.pair,
                                sampled_at=timestamp, file="obstacle_preview/depth_raw/"+file))
        elif b-a > 1:
            ambiguous += 1
    # Reject many-to-one associations as well; choosing the first hides ambiguity.
    multiplicity = Counter((m["camera_generation"], m["pair_monotonic_s"]) for m in matches)
    good = [m for m in matches if multiplicity[(m["camera_generation"], m["pair_monotonic_s"])] == 1]
    return dict(unique_depth_samples=len(unique), duplicate_index_rows=duplicates,
                clock_tolerance_s=1e-6, ambiguous_depth_samples=ambiguous+len(matches)-len(good),
                matched_frames=len(good), matches=good)


def audit(run):
    run = Path(run)
    folder = run / "vio_recording"
    metadata = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    if metadata.get("schema") != "gemini.vio.sidecar.v1":
        raise ValueError("unsupported VIO recording schema")
    hz = float(metadata["nominal_hz"])
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError("invalid nominal IMU rate")
    imu_gap = 1.75e6/hz
    images, size = read_images(folder)
    epochs, counts, switches = read_imu_epochs(folder/"imu.csv", imu_gap)
    pairing = pair_images(images, epochs, 200000)
    legacy = metadata.get("pairing", {})
    return dict(run=run.name, schema="attue.archive.v1", device=metadata.get("rgbd_calibration", {}).get("device", {}).get("name"),
                gray_frames=len(images), gray_bytes=size, imu_rows=dict(counts),
                imu_host_source_switches=dict(switches), max_imu_gap_us=imu_gap,
                max_image_gap_us=200000, reported_recording_counts=metadata.get("counts"),
                recorder_strict_report=dict(status=legacy.get("status"), reasons=legacy.get("reasons"),
                                            paired_frames=legacy.get("counts", {}).get("paired_images"),
                                            intervals=legacy.get("intervals", [])),
                device_clock_recalculation=pairing, registered_depth=registered_depth(run, images))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.run), ensure_ascii=False, allow_nan=False, indent=2)
    if args.output:
        args.output.write_text(result+"\n", encoding="utf-8")
    else:
        print(result)


if __name__ == "__main__":
    main()
