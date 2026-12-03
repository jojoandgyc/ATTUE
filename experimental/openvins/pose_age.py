"""Measure the ARM64 VIO replay service time and reconstruct pose age on the archived sensor clock."""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from bisect import bisect_left, bisect_right
from pathlib import Path

import cv2
import numpy as np


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader();w.writerows(rows)


def stats(values):
    if not len(values):
        return dict(n=0)
    p=np.percentile(values,[50,95,100])
    return dict(n=len(values),p50=float(p[0]),p95=float(p[1]),max=float(p[2]))


def preprocess(run,meta):
    # The recorder never logged its gray completion timestamp. Time its pixel operations on-board.
    # The luma kernel uses 8 recorded BGR crops for cost only; each remap uses the exact saved gray pixels.
    cv2.setNumThreads(2)
    video=cv2.VideoCapture(str(run/"camera_raw.avi"))
    bgr=[]
    for i in range(40):
        ok,img=video.read()
        if not ok:break
        if i%5==0:bgr.append(np.ascontiguousarray(img[:720,:1280]))
    video.release()
    if not bgr or any(im.shape!=(720,1280,3) for im in bgr):
        raise ValueError("the representative camera color crops do not match Gemini 335 720p")
    K=np.array(meta["source_K"]);D=np.array(meta["source_distortion_cv"]);P=np.array(meta["K_rectified"])
    maps=cv2.initUndistortRectifyMap(K,D,np.eye(3),P,tuple(meta["size"]),cv2.CV_32FC1)
    caps=set(meta["image_caps"]); costs={}
    with (run/"vio_recording/gray8.bin").open("rb") as stream:
        for row in read_csv(run/"vio_recording/gray_index.csv"):
            cap=int(row["capture_frame_id"])
            if cap not in caps or int(row['camera_generation'])!=meta['camera_generation']:continue
            stream.seek(int(row["offset"]))
            gray=np.frombuffer(stream.read(int(row["bytes"])),np.uint8).reshape(int(row["height"]),int(row["width"]))
            start=time.perf_counter()
            sample=bgr[len(costs)%len(bgr)][::2,::2].astype(np.uint16)
            _=((29*sample[:,:,0]+150*sample[:,:,1]+77*sample[:,:,2]+128)>>8).astype(np.uint8)
            split=time.perf_counter()
            cv2.remap(gray,*maps,cv2.INTER_LINEAR)
            done=time.perf_counter()
            costs[cap]=((split-start)*1000,(done-split)*1000)
    return costs


def worker(project,run,scratch):
    from experimental.slam.graph import run_graph
    pose=project/"experimental/openvins/results/history_1401/cap1008-1923"
    count=0
    while not (scratch/"stop").exists():
        run_graph(run,pose,scratch/"graph")
        count+=1
        (scratch/"ready").write_text(str(count))


def input_clocks(run,meta):
    captures={};controls=[]
    with (run/"events.jsonl").open() as f:
        for l in f:
            ev=json.loads(l)
            if ev["event"]=="capture":
                t=ev.get("camera_timing",{})
                if t.get("capture_generation")==meta["camera_generation"]:
                    captures[ev["capture_id"]]=(int(t["color_device_us"]),float(t["color_capture_monotonic"]),
                                                float(ev["emitted_at"]),float(ev["input_read_completed_at"]))
            elif ev["event"]=="observation_control_wait":
                controls.append(float(ev["snapshot_at"]))
    raw={k:([],[]) for k in ("gyro","accel")}
    for r in read_csv(run/"vio_recording/imu.csv"):
        if int(r["camera_generation"])!=meta["camera_generation"] or int(r["provider_generation"])!=meta["provider_generation"]:
            continue
        times,arrivals=raw[r["kind"]];times.append(int(r["device_us"]));arrivals.append(float(r["arrival_monotonic_s"]))
    if any(np.any(np.diff(times)<=0) for times,_ in raw.values()):
        raise ValueError("IMU devices reset within the selected generation")
    return captures,controls,raw


def imu_ready(device_us,raw):
    available=[]
    for times,arrivals in raw.values():
        right=bisect_left(times, device_us)
        if right>=len(times) or (right==0 and times[0]!=device_us):
            raise ValueError("exported IMU row has no raw sample brackets")
        available.append(arrivals[right])
        if times[right]!=device_us:
            available.append(arrivals[right-1])
    return max(available)


def tick_ages(ticks,frames):
    ready=[(r["estimated_pose_ready_s"],r["exposure_s"],r["cap"]) for r in frames if r["initialized"]]
    values=[x[0] for x in ready]
    result=[]
    for tick in ticks:
        j=bisect_right(values,tick)-1
        result.append(dict(tick_s=float(tick),cap=ready[j][2] if j>=0 else None,
                           pose_age_ms=float((tick-ready[j][1])*1e3) if j>=0 else None))
    return result


def evaluate(run,dataset,meta,timing,costs,output,label,load):
    captures,actual,imu=input_clocks(run,meta)
    raw_rows=read_csv(timing)
    ticks=np.array([int(r["#timestamp [ns]"])//1000 for r in read_csv(dataset/"mav0/imu0/data.csv")])
    available=np.maximum.accumulate([imu_ready(t,imu) for t in ticks])
    until=dict(zip(ticks,available))
    frames=[];queues={};last_done=last_gray=0.
    if len(raw_rows)!=len(meta["image_caps"]): raise ValueError("missing timing rows")
    for cap,timing_row in zip(meta["image_caps"],raw_rows):
        us,exposure,offer_floor,input_ready=captures[cap]
        if int(timing_row["color_device_ns"])!=1000*us:raise ValueError("camera clocks disagree")
        imu_end=int(timing_row["imu_until_ns"])//1000
        if imu_end not in until or imu_end<us:raise ValueError("missing IMU slice")
        luma_ms,rectify_ms=costs[cap]
        gray_ready=max(last_gray,offer_floor)+(luma_ms+rectify_ms)*.001
        imu_received=float(until[imu_end])
        ready=max(gray_ready,imu_received)
        service=float(timing_row["imu_feed_ms"])+float(timing_row["camera_feed_ms"])
        begin=max(last_done,ready)
        done=begin+service*.001
        frames.append(dict(cap=cap,color_device_us=us,imu_until_us=imu_end,exposure_s=exposure,
                           input_read_completed_s=input_ready,recorder_before_offer_s=offer_floor,
                           imu_bracket_arrived_s=imu_received,gray_luma_ms=luma_ms,gray_rectify_ms=rectify_ms,
                           estimated_gray_ready_s=gray_ready,estimated_service_start_s=begin,
                           measured_service_ms=service,archive_png_io_ms=float(timing_row["archive_png_io_ms"]),
                           initialized=int(timing_row["initialized"]),estimated_pose_ready_s=done,
                           estimate_ready_age_ms=(done-exposure)*1000))
        last_done=done;last_gray=gray_ready
    first,last=frames[0]["exposure_s"],frames[-1]["exposure_s"]
    all_actual=[t for t in actual if first<=t<=last]
    ideal=tick_ages(np.arange(all_actual[0],last+1e-8,.05),frames)
    actual_rows=tick_ages(all_actual,frames)
    valid=[r for r in frames if r["initialized"]]
    metrics=dict(label=label,frames=len(frames),initialized=len(valid),first_state_cap=valid[0]["cap"],
                 input_rate_hz=(len(frames)-1)/(last-first),
                 service_ms=stats([r["measured_service_ms"] for r in frames]),
                 bgr_read_age_ms=stats([1e3*(r["input_read_completed_s"]-r["exposure_s"]) for r in frames]),
                 gray_stage_ms=stats([r["gray_luma_ms"]+r["gray_rectify_ms"] for r in frames]),
                 lower_bound_to_gray_offer_age_ms=stats([1e3*(r["recorder_before_offer_s"]-r["exposure_s"]) for r in frames]),
                 imu_bracket_arrival_age_ms=stats([(r["imu_bracket_arrived_s"]-r["exposure_s"])*1e3 for r in frames]),
                 gray_estimated_available_age_ms=stats([(r["estimated_gray_ready_s"]-r["exposure_s"])*1e3 for r in frames]),
                 estimated_pose_ready_age_ms=stats([r["estimate_ready_age_ms"] for r in valid]),
                 estimated_ideal_20Hz_pose_age_ms=stats([r["pose_age_ms"] for r in ideal if r["cap"] is not None]),
                 ideal_20Hz_total_ticks=len(ideal),
                 actual_recorded_tick_pose_age_ms=stats([r["pose_age_ms"] for r in actual_rows if r["cap"] is not None]),
                 actual_recorded_total_ticks=len(actual_rows),
                 max_reconstructed_queue_wait_ms=max((r["estimated_service_start_s"]-max(r["imu_bracket_arrived_s"],r["estimated_gray_ready_s"]))*1e3 for r in frames),
                 concurrent_workload_completed_iterations=load)
    for fname,rows in (("frames",frames),("ideal20hz",ideal),("recorded_ticks",actual_rows)):
        write_csv(output/(label+"_"+fname+".csv"),rows)
    return metrics


def compare(project,run,build,dataset,config,masks,output):
    meta=json.loads((dataset/"metadata.json").read_text())
    output.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONPATH=str(project))
    metrics={}
    with tempfile.TemporaryDirectory(prefix="attue_pose_age_") as td:
        td=Path(td)
        for label in ("solo","concurrent_slam"):
            proc=None;count=0
            with (td/(label+"_vio.log")).open("w") as log, (td/"slam.log").open("a") as sl:
                try:
                    if label=="concurrent_slam":
                        proc=subprocess.Popen([sys.executable,"-m","experimental.openvins.pose_age","--worker",str(project),str(run),str(td)],
                                              env=env,stdout=sl,stderr=subprocess.STDOUT)
                        deadline=time.monotonic()+30
                        while not (td/"ready").exists():
                            if time.monotonic()>deadline or proc.poll() is not None:
                                raise RuntimeError("SLAM worker did not complete a first map")
                            time.sleep(.05)
                    costs=preprocess(run,meta)
                    timing=output/(label+"_engine.csv")
                    subprocess.run([build,dataset,config,td/(label+"_poses.csv"),masks,timing],stdout=log,stderr=subprocess.STDOUT,
                                   env=env,check=True)
                    if proc:
                        (td/"stop").touch();proc.wait(timeout=30)
                        if proc.returncode:raise RuntimeError("SLAM worker failed")
                        count=int((td/"ready").read_text())
                finally:
                    if proc and proc.poll() is None:
                        (td/"stop").touch();proc.wait(timeout=30)
            metrics[label]=evaluate(run,dataset,meta,timing,costs,output,label,count)
    (output/"summary.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n")
    print(json.dumps(metrics,indent=2))


def main():
    if sys.argv[1:2]==["--worker"]:
        worker(*map(Path,sys.argv[2:]));return
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","binary","dataset","config","masks","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    compare(Path(__file__).resolve().parents[2],a.run,a.binary,a.dataset,a.config,a.masks,a.output)


if __name__=="__main__":
    main()

