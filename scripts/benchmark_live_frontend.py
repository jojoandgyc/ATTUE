"""Wall-clock offline load test. Import ATTUE from PYTHONPATH for isolated A/B runs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np

from attue.live_control import Executor
from attue.live_pointcloud import LivePointCloud
from attue.live_sensor import LiveSensorHub
from attue.live_session import Navigation


def distribution(values):
    return dict(zip(("p50","p95","max"),np.round(np.percentile(values,[50,95,100]),2))) if values else {}


def inputs(run,scene_cap,start_cap,seconds):
    captured,registered,detected,ranges = {},{},{},{}
    for line in (run/"events.jsonl").open():
        row = json.loads(line)
        kind = row["event"]
        if kind == "capture":
            captured[row["capture_id"]] = row
        elif kind == "camera_registered_pair" and row["status"] == "published":
            registered[row["source_monotonic"]] = row
        elif kind == "target":
            detected[row["target"]["capture_id"]] = row
        elif kind == "range":
            ranges[row["range"]["capture_id"]] = row
        elif kind == "attue_session_config":
            session = row
        elif kind == "startup":
            config = row["controller"]
    scene = next(r for s in (run/"scenes"/"index.jsonl").open() if (r:=json.loads(s))["cap"]==scene_cap)
    prefix = str(run/"scenes"/scene["key"])
    image = cv2.imread(prefix+"-gray.png",cv2.IMREAD_GRAYSCALE)
    depth = cv2.imread(prefix+"-depth-mm.png",cv2.IMREAD_UNCHANGED)
    target,ref = detected[scene_cap],ranges[scene_cap]["range"]
    if image is None or depth is None or not target["target"]["detected"] or not ref["longitudinal_qualified"]:
        raise ValueError("choose a recorded RGB-D CAP with a bound detection and measured range")
    # The archive retained intensity. Recreate the runtime's three-channel
    # storage/layout; there is no inference on artificial chroma.
    image = cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
    queue = []
    for i in range(round(seconds*30)):
        cap = start_cap+i
        row = captured[cap]
        source = row["captured_at"]
        pair = registered.get(source)
        queue.append((i/30+row["emitted_at"]-source,i,"image",None))
        if pair:
            queue.append((i/30+pair["registered_published_monotonic"]-source,i,"depth",pair))
        if cap in detected and detected[cap]["target"]["detected"]:
            queue.append((i/30+detected[cap]["emitted_at"]-source,i,"target",None))
        if cap in ranges:
            queue.append((i/30+ranges[cap]["emitted_at"]-source,i,"range",None))
    return session,config,scene,image,depth,target,ref,sorted(queue)


class Events:
    def __init__(self):
        self.rows=[]

    def emit(self,kind,**fields):
        if kind in ("attue_tick","attue_write","attue_control_view","attue_map","attue_plan",
                     "attue_navigation_failure","attue_graph_unavailable","attue_recovery","attue_scene_archive",
                     "attue_feedback","attue_metric_ready","attue_pointcloud_close"):
            self.rows.append((time.monotonic(),kind,fields))


class SimulatedMotor:
    """Stationary sensor scene and stationary wheel feedback, no physical response model."""
    def __init__(self,pair_seconds):
        self.pair_seconds = pair_seconds
        self.guard = None
        self.confirmed_pair = (0,0)

    def feedback(self):
        return dict(timestamp=time.monotonic(),left_rpm=0.,right_rpm=0.)

    def write(self,intent):
        moving = bool(intent.left_rpm or intent.right_rpm)
        if moving:
            self.guard(intent,pair_start=True)
        time.sleep(self.pair_seconds/2)
        if moving:
            self.guard(intent)
        time.sleep(self.pair_seconds/2)
        self.confirmed_pair = (intent.left_rpm,intent.right_rpm)
        return dict(kind="speed" if moving else "stop",dispatched=True,acknowledged=True,
                    completed_at=time.monotonic())


def benchmark(run,scene_cap,start_cap,duration,warmup,pair_seconds,legacy,*, pointcloud=False,scene_archive=True):
    import sys
    sys.path.insert(0,str(legacy))
    from continuous_follow.navigation_runtime import WheelModel,motion_since
    from continuous_follow.types import MotionIntent
    cv2.setNumThreads(1)
    session,config,scene,image,depth,target,ref,queue = inputs(run,scene_cap,start_cap,duration)
    settings=session["config"]
    model=WheelModel(**settings["wheel_model"])
    mount=settings["mount"]
    events=Events()
    hub=LiveSensorHub(mount)
    hub.calibration(scene["binding"])
    hub.operator(None)  # already confirmed for this input-only test
    stop=threading.Event()
    motor=SimulatedMotor(pair_seconds)
    cancelled=[]
    writer_errors=[]
    writer_jitter=[]
    delivery_jitter=[]
    applied=[]
    with tempfile.TemporaryDirectory(prefix="attue-bench-") as output:
        cloud=LivePointCloud(Path(output)/"pointcloud",mount,wheel_model=model) if pointcloud else None
        nav=Navigation(hub,mount,events,output,start_clear_m=session["operator_checked_start_clear_m"],
                       wheel_model=model,motion_since=motion_since,pointcloud=cloud,scene_archive=scene_archive).start()
        executor=Executor(motor,model,SimpleNamespace(**config),nav,events,stop,MotionIntent,motion_since,
                          motion_attempted=nav.motion_attempted)
        motor.guard=executor.guard
        class Withdrawn(Exception):
            pass
        executor.cancel_error=Withdrawn
        start=time.monotonic()+.1
        def write_loop():
            try:
                tick=0
                while not stop.is_set():
                    due=start+tick*.05
                    if stop.wait(max(0.,due-time.monotonic())):
                        break
                    now=time.monotonic()
                    writer_jitter.append((now-due)*1000)
                    hub.infrared(None,now)
                    if tick%2==0:
                        executor.feedback()
                    try:
                        executor.tick()
                    except Withdrawn as exc:
                        cancelled.append(str(exc))
                        executor.history.clear()
                        executor.last_pair=None
                        executor.not_before=time.monotonic()
                        # In this simulator a withdrawn pair is cancelled as one
                        # unit and the fallback STOP is acknowledged by both sides.
                        motor.write(SimpleNamespace(left_rpm=0,right_rpm=0))
                    applied.append((now,any(motor.confirmed_pair)))
                    tick=max(tick+1,int((time.monotonic()-start)/.05))
            except Exception as exc:
                writer_errors.append(repr(exc))
                stop.set()
        writer=threading.Thread(target=write_loop,name="attue-simulated-writer")
        writer.start()
        try:
            for when,i,kind,pair in queue:
                if when >= duration or stop.wait(max(0.,start+when-time.monotonic())):
                    break
                stamp=start+i/30
                delivery_jitter.append((time.monotonic()-start-when)*1000)
                cap=i+1
                if kind=="image":
                    hub.image(cap,stamp,1,image.copy())
                elif kind=="depth":
                    skew=(pair["depth_device_us"]-pair["color_device_us"])*1.e-6
                    color=stamp-min(0.,skew)
                    hub.depth(stamp,1,depth.copy(),dict(timestamp_source="color:global,depth:global",
                        source_monotonic=stamp,capture_generation=1,arrival_monotonic=time.monotonic(),
                        color_device_us=pair["color_device_us"],depth_device_us=pair["depth_device_us"],
                        color_capture_monotonic=color,depth_capture_monotonic=color+skew))
                elif kind=="target":
                    body=dict(target["target"],capture_id=cap,captured_at=stamp,last_seen_at=stamp)
                    hub.target(body,target["candidates"],target.get("correction"),target.get("reacquire"))
                else:
                    hub.range(dict(ref,capture_id=cap,sampled_at=stamp,roi_timestamp=stamp))
            stop.wait(max(0.,start+duration-time.monotonic()))
        finally:
            stop.set()
            writer.join()
            nav.close()
        if writer_errors or nav.error:
            raise RuntimeError(f"writer: {writer_errors}, navigation: {nav.error}")
    grouped={}
    for t,kind,row in events.rows:
        if start+warmup<=t<=start+duration:
            grouped.setdefault(kind,[]).append(row)
    ticks=grouped.get("attue_tick",[]);plans=grouped.get("attue_plan",[]);views=grouped.get("attue_control_view",[])
    feedback=[r["sampled_at"] for r in grouped.get("attue_feedback",[])]
    feedback_gaps=[b-a for a,b in zip(feedback,feedback[1:])]
    streak=longest=0
    nonzero=0
    for row in ticks:
        if row["left_rpm"] or row["right_rpm"]:
            streak+=1;nonzero+=1;longest=max(longest,streak)
        else:
            streak=0
    held=[moving for t,moving in applied if start+warmup<=t<start+duration]
    streak=ack_streak=0
    for moving in held:
        streak=streak+1 if moving else 0
        ack_streak=max(ack_streak,streak)
    return dict(physical_io=False,scene=scene_cap,timing_caps=[start_cap,start_cap+round(duration*30)-1],
         repeated_geometry=True,mechanical_model="locked wheels, zero feedback at 10 Hz",
          pointcloud=pointcloud,scene_archive=scene_archive,legacy_vio_archive=False,
         duration_s=duration,warmup_excluded_s=warmup,pair_delay_ms=pair_seconds*1000,
         inputs_scheduled=dict(Counter(k for t,i,k,p in queue if t<duration)),
         input_delivery_late_ms=distribution(delivery_jitter),writer_tick_late_ms=distribution(writer_jitter),
         ticks=len(ticks),nonzero_ticks=nonzero,longest_nonzero_ticks=longest,
         confirmed_nonzero_ticks=sum(held),longest_confirmed_nonzero_ticks=ack_streak,
         nonzero_ack_writes=sum(bool(r["left_rpm"] or r["right_rpm"]) for r in grouped.get("attue_write",[])),
         cancellations_including_warmup=dict(Counter(cancelled)),tick_reasons=dict(Counter(r["reason"] for r in ticks)),
         plan_reasons=dict(Counter(r["reason"] for r in plans)),control_views=len(views),
         control_view_age_ms=distribution([(r["published"]-r["exposure"])*1000 for r in views]),
          control_views_within_250ms=sum(0<=r["published"]-r["exposure"]<.25 for r in views),
          feedback_intervals=len(feedback_gaps),feedback_gaps_over_150ms=sum(d>.15+1e-9 for d in feedback_gaps),
          feedback_intervals_ms=distribution([d*1000 for d in feedback_gaps]),
          saved_scenes=nav.recorder.saved if nav.recorder else 0,
          pointcloud_submitted=cloud.submitted if cloud else 0,
         plan_map_age_ms=distribution([(r["plan_ready"]-r["map_exposure"])*1000 for r in plans]),
         plan_target_age_ms=distribution([(r["plan_ready"]-r["target_exposure"])*1000 for r in plans]),
         visual_publish_age_ms=distribution([(r["published"]-r["exposure"])*1000 for r in grouped.get("attue_map",[])]),
         graph_errors=[r for _,k,r in events.rows if k=="attue_graph_unavailable"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--scene",type=int,default=782)
    p.add_argument("--start-cap",type=int,default=650)
    p.add_argument("--duration",type=float,default=12.)
    p.add_argument("--warmup",type=float,default=2.)
    p.add_argument("--pair-ms",type=float,default=28.)
    p.add_argument("--pointcloud",action="store_true",help="write the diagnostic PLY to temporary storage")
    p.add_argument("--no-scene-archive",action="store_true",help="omit the sparse navigation snapshots")
    p.add_argument("--output",type=Path,help="optional machine-readable result file")
    p.add_argument("--legacy",type=Path,default=Path("/home/topeet/Desktop/rk_car_runtime_module"))
    args=p.parse_args()
    if not 0<=args.warmup<args.duration or not 0<=args.pair_ms<100:
        p.error("require 0 <= warmup < duration and 0 <= pair-ms < 100")
    result=json.dumps(benchmark(args.run,args.scene,args.start_cap,args.duration,args.warmup,
                                 args.pair_ms/1000,args.legacy,pointcloud=args.pointcloud,
                                 scene_archive=not args.no_scene_archive),indent=2)
    if args.output:
        args.output.write_text(result+"\n",encoding="utf-8")
    print(result)
