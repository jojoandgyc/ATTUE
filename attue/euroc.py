"""Export a continuous monocular/IMU segment into EuRoC sensor CSV layout."""
import argparse
import csv
import json
from bisect import bisect_left, bisect_right
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .archive import csv_rows, pair_images, read_images, read_imu_epochs
from .visual_odometry import camera_parameters


def sdk_transforms(meta):
    info = meta["imu_to_color"]
    rgbd = meta["rgbd_calibration"]
    if (info.get("valid") is not True or not info.get("serial")
            or info["serial"] != rgbd["device"].get("serial")
            or info.get("direction") != "source_IMU_profile_to_target_active_COLOR_profile"
            or info.get("rotation_order") != "row_major_3x3"
            or info.get("translation_unit") != "mm"
            or meta.get("imu_units") != {"accel":"m/s^2", "gyro":"rad/s"}
            or meta.get("imu_axes") != "SDK sensor native, before axis_map and bias"):
        raise ValueError("unknown IMU calibration, units, axes or transform convention")
    transforms = {}
    for kind in ("gyro", "accel"):
        sensor = info["sensors"][kind]
        rotation = np.asarray(sensor["rotation"], float).reshape(3,3)
        translation = np.asarray(sensor["translation_mm"], float).reshape(3)/1000
        if (sensor.get("valid") is not True or not np.isfinite(translation).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
                or abs(np.linalg.det(rotation)-1) > 1e-4):
            raise ValueError("invalid factory sensor transform")
        pose = np.eye(4)
        pose[:3,:3], pose[:3,3] = rotation, translation
        transforms[kind] = pose
    if not np.allclose(transforms["gyro"][:3,3],transforms["accel"][:3,3],atol=1e-6,rtol=0):
        raise ValueError("non-coincident sensor origins need a validated lever-arm model")
    return transforms


def choose_segment(segments, images, first_cap, last_cap):
    if (first_cap is None) != (last_cap is None):
        raise ValueError("supply both first and last capture IDs")
    if not segments:
        raise ValueError("no continuous camera/IMU segment")
    if first_cap is None:
        whole = max(segments, key=lambda s:s["last_device_us"]-s["first_device_us"])
        a,b = whole["first_index_row"]-1, whole["last_index_row"]
        if b-a < 2:
            raise ValueError("no segment with two images")
        return whole,a,b
    candidates = []
    for seg in segments:
        start,stop = seg["first_index_row"]-1, seg["last_index_row"]
        caps = [im.cap for im in images[start:stop]]
        i,j = bisect_left(caps,first_cap), bisect_left(caps,last_cap)
        if i < j < len(caps) and caps[i] == first_cap and caps[j] == last_cap:
            candidates.append((seg,start+i,start+j+1))
    if len(candidates) != 1:
        raise ValueError("capture endpoints missing, ambiguous or span a discontinuity")
    return candidates[0]


def epoch_vectors(path, epochs, seg, first_us, last_us):
    """Recover XYZ using CSV row order, including when device time repeats after reset."""
    selected = []
    offsets = {"gyro":0,"accel":0}
    for (cg,pg), streams in epochs:
        if ((cg,pg) == (seg["camera_generation"],seg["provider_generation"])
                and all(len(streams.get(k,[])) >= 2 and streams[k][0][0] <= first_us
                        and last_us <= streams[k][-1][0] for k in offsets)):
            selected.append((offsets.copy(), streams))
        for k,samples in streams.items():
            offsets[k] += len(samples)
    if len(selected) != 1:
        raise ValueError("no unique IMU epoch for the selected images")
    starts, streams = selected[0]
    count = {"gyro":0,"accel":0}
    data = {"gyro":[],"accel":[]}
    for row in csv_rows(path):
        k = row["kind"]
        i = count[k]-starts[k]
        if 0 <= i < len(streams[k]):
            if int(row["device_us"]) != streams[k][i][0]:
                raise ValueError("IMU archive changed during export")
            data[k].append([float(row[axis]) for axis in ("x","y","z")])
        count[k] += 1
    return {k:(np.array([s[0] for s in streams[k]], dtype=np.int64),
               np.array(data[k], dtype=float)) for k in data}


def common_imu(data, first, last, accel_to_gyro):
    """Aligned native gyro ticks, plus interpolated boundary rows only when needed."""
    ts_w,w = data["gyro"]
    ts_a,a = data["accel"]
    if max(ts_w[0],ts_a[0]) > first or min(ts_w[-1],ts_a[-1]) < last:
        raise ValueError("insufficient overlapping IMU support")
    # Include one real gyro timestamp on either side when supported by accel.
    lo = max(bisect_left(ts_w,ts_a[0]),bisect_right(ts_w,first)-1)
    hi = min(bisect_right(ts_w,ts_a[-1]),bisect_left(ts_w,last)+1)
    ticks = list(ts_w[lo:hi])
    if not ticks or ticks[0] > first:
        ticks.insert(0,first)
    if ticks[-1] < last:
        ticks.append(last)
    t = np.array(ticks,dtype=np.int64)
    def interp(source, values):
        return np.column_stack([np.interp(t,source,values[:,j]) for j in range(3)])
    return t, interp(ts_w,w), interp(ts_a,a) @ accel_to_gyro.T


def export(run, output, first_cap=None, last_cap=None):
    run, output = Path(run), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists: {output}")
    folder = run/"vio_recording"
    meta = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    if (meta.get("schema") != "gemini.vio.sidecar.v1" or "source[::2,::2]" not in meta["image_encoding"]):
        raise ValueError("unsupported archive or grayscale decimation convention")
    transforms = sdk_transforms(meta)
    images, _ = read_images(folder)
    index = list(csv_rows(folder/"gray_index.csv"))
    rate = float(meta["nominal_hz"])
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("invalid nominal IMU rate")
    epochs, _, _ = read_imu_epochs(folder/"imu.csv",1.75e6/rate)
    analysis = pair_images(images, epochs, 200000)
    seg, start, stop = choose_segment(analysis["segments"],images,first_cap,last_cap)
    selected = images[start:stop]
    if seg["camera_generation"] != meta.get("camera_generation"):
        raise ValueError("no calibration for selected camera generation")
    intr = meta["rgbd_calibration"]["color_intrinsics"]
    sw,sh = int(intr["width"]),int(intr["height"])
    if not (0 <= intr["cx"] < sw and 0 <= intr["cy"] < sh):
        raise ValueError("principal point outside source image")
    for row in index[start:stop]:
        if (int(row["source_width"]),int(row["source_height"])) != (sw,sh):
            raise ValueError("source dimensions mismatch color calibration")
    shape = ((sh+1)//2,(sw+1)//2)
    size = shape[::-1]
    old_k,dist = camera_parameters(meta,shape)
    new_k,roi = cv2.getOptimalNewCameraMatrix(old_k,dist,size,0,size)
    if roi[2] < 2 or roi[3] < 2 or not np.isfinite(new_k).all():
        raise ValueError("invalid rectification")
    map_x,map_y = cv2.initUndistortRectifyMap(old_k,dist,np.eye(3),new_k,size,cv2.CV_32FC1)
    x,y,width,height = map(int,roi)
    cropped_k = new_k.copy()
    cropped_k[0,2] -= x
    cropped_k[1,2] -= y
    first,last = selected[0].device, selected[-1].device
    vectors = epoch_vectors(folder/"imu.csv",epochs,seg,first,last)
    gyro = transforms["gyro"]
    accel_to_gyro = gyro[:3,:3].T @ transforms["accel"][:3,:3]
    ticks,w,a = common_imu(vectors,first,last,accel_to_gyro)
    # Stage in the same filesystem so a partial export is never published as complete.
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".attue-export-",dir=output.parent) as tmp:
        product = Path(tmp)/"dataset"
        cam = product/"mav0/cam0"
        imu = product/"mav0/imu0"
        (cam/"data").mkdir(parents=True)
        imu.mkdir()
        with (folder/"gray8.bin").open("rb") as raw, (cam/"data.csv").open("w",newline="",encoding="ascii") as f:
            rows = csv.writer(f)
            rows.writerow(["#timestamp [ns]","filename"])
            for image,row in zip(selected,index[start:stop]):
                raw.seek(int(row["offset"]))
                pixels = np.frombuffer(raw.read(int(row["bytes"])),np.uint8).reshape(shape)
                rect = cv2.remap(pixels,map_x,map_y,cv2.INTER_LINEAR)[y:y+height,x:x+width]
                timestamp = image.device*1000
                name = f"{timestamp}.png"
                encoded, png = cv2.imencode(".png",rect)
                if not encoded:
                    raise OSError("PNG encoding failed")
                (cam/"data"/name).write_bytes(png.tobytes())
                rows.writerow([timestamp,name])
        with (imu/"data.csv").open("w",newline="",encoding="ascii") as f:
            rows = csv.writer(f)
            rows.writerow(["#timestamp [ns]","w_RS_S_x [rad s^-1]","w_RS_S_y [rad s^-1]",
                           "w_RS_S_z [rad s^-1]","a_RS_S_x [m s^-2]","a_RS_S_y [m s^-2]","a_RS_S_z [m s^-2]"])
            for t, omega, acc in zip(ticks,w,a):
                rows.writerow([int(t)*1000,*omega,*acc])
        report = dict(schema="attue.euroc-preparation.v1",run=run.name,dataset_layout="EuRoC sensor CSV",
                      camera_generation=seg["camera_generation"],provider_generation=seg["provider_generation"],
                      first_cap=selected[0].cap,last_cap=selected[-1].cap,
                      image_caps=[i.cap for i in selected],images=len(selected),imu_rows=len(ticks),
                      device_time_unit="ns = recorded device_us * 1000",camera_model="pinhole",
                      K_rectified=cropped_k.tolist(),size=[width,height],distortion_model="radtan",
                      distortion=[0.,0.,0.,0.],source_K=old_k.tolist(),source_distortion_cv=dist.tolist(),
                      T_cam0_from_imu0_factory=gyro.tolist(),imu0_frame="native gyro axes, accel rotated into gyro axes",
                      interpolation="linear within the selected IMU epoch on overlapping device times",
                      gyro_noise_density=None,accel_noise_density=None,gyro_bias_random_walk=None,
                      accel_bias_random_walk=None,camera_imu_time_offset_s=None,
                      pending=["independent exposure-to-IMU time offset","IMU noise and bias characterization",
                               "dynamic check of housing axes and camera-to-IMU extrinsics"],
                      result="Sensor export only; OpenVINS was not executed and no trajectory is estimated.")
        (product/"metadata.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if output.exists():
            raise FileExistsError(str(output))
        product.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--first-cap",type=int)
    parser.add_argument("--last-cap",type=int)
    args = parser.parse_args()
    out = export(args.run,args.output,args.first_cap,args.last_cap)
    print(json.dumps({k:out[k] for k in ("first_cap","last_cap","images","imu_rows","size","result")}))


if __name__ == "__main__":
    main()
