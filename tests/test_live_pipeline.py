"""Deterministic 20 Hz field-loop integration, using only simulated inputs/motor.

The board's normal WheelModel, motion_since and MotionIntent are pure software
dependencies. The real Navigation, LivePlanner, Executor and write guard run.
No hardware package or device is started. Set ATTUE_LEGACY_ROOT if needed.
"""
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import json
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from attue.live_control import Executor
from attue.live_mapping import MappingResult, ORIGIN
from attue.live_sensor import Person, SensorBatch
from attue.live_session import Navigation
from attue.perception import GRID_SHAPE, RESOLUTION


LEGACY=Path(os.environ.get("ATTUE_LEGACY_ROOT",Path.home()/"Desktop/rk_car_runtime_module"))
IDENTITY=(11,2,4)
MOUNT=dict(camera_x_m=.58,camera_y_m=0.,camera_height_m=.7,pitch_down_deg=0.,roll_indicator_deg=0.)


class Clock:
    def __init__(self):
        self.tick=0

    def __call__(self):
        return 10.+self.tick*.05


class FakeHub:
    def __init__(self):
        self.batch=SensorBatch((),(),(),())
        self.readings=[]
        self.hazard=None

    def poll(self):
        previous,self.batch=self.batch,SensorBatch((),(),(),())
        return previous

    def interlock(self,now):
        return self.hazard

    def authority(self):
        return 1,IDENTITY

    def wheel(self,row,*,accepted):
        self.readings.append((row,accepted))


class DelayedMapper:
    """Captures enter the real dispatcher first; map completion can lag one or more ticks."""
    def __init__(self):
        self.result=self.error=self.pending=None

    def submit(self,packet):
        self.pending=packet.cap

    def latest(self):
        return self.result

    def close(self):
        pass


class Trace:
    def __init__(self):
        self.rows=[]

    def emit(self,kind,**fields):
        self.rows.append((kind,fields))


class Motor:
    def __init__(self,clock):
        self.clock=clock
        self.commands=[]
        self.pair=(0,0)
        self.guard=None

    def write(self,intent):
        if not intent.stop:
            self.guard(intent,pair_start=True)
        self.commands.append(intent)
        self.pair=(intent.left_rpm,intent.right_rpm)
        return {"acknowledged":True}

    def feedback(self):
        # A separate sampled reading of the previous write arrives on this tick.
        return dict(timestamp=self.clock(),left_rpm=self.pair[0],right_rpm=self.pair[1])


@unittest.skipUnless((LEGACY/"continuous_follow/navigation_runtime.py").is_file(),
                     "requires existing board wheel model and MotionIntent or ATTUE_LEGACY_ROOT")
class LivePipelineTest(unittest.TestCase):
    def rendered_room(self,start_clear):
        from attue.live_mapping import LocalMapper
        from attue.live_sensor import LiveSensorHub
        from attue import perception as pc
        sys.path.insert(0,str(LEGACY))
        try:
            from continuous_follow.navigation_runtime import WheelModel,motion_since
            from continuous_follow.types import MotionIntent
        finally:
            sys.path.remove(str(LEGACY))
        recording=LEGACY/"run_continuous_follow_logs/run_20261122_140146_46230_6600f109"
        calibration=recording/"obstacle_preview/depth_raw/frames.jsonl"
        if not calibration.is_file():
            self.skipTest("requires archived calibration and mount; no device fallback")
        with calibration.open(encoding="utf-8") as stream:
            recorded=json.loads(stream.readline())
        mount=recorded["report"]["ground_filter"]["mount"]
        binding=recorded["camera_binding"]
        shape=(binding["intrinsics"]["height"],binding["intrinsics"]["width"])
        geom=pc.camera_geometry(binding,shape)
        # Render the rectangular room and the moving person's measured surfaces into
        # separate optical domains. Color is raw K6; D2C is ideal pinhole depth.
        v,u=np.mgrid[:shape[0],:shape[1]]
        rays=pc.registered_ray(u,v,geom)
        raw=pc.optical_ray(u[::2,::2],v[::2,::2],geom)
        def to_world(ray):
            direction=np.concatenate((ray,np.ones(ray.shape[:2]+(1,))),axis=2)
            return direction@pc._rotation(mount["pitch_down_deg"],mount["roll_indicator_deg"]).T
        depth_rays=to_world(rays);raw_rays=to_world(raw)
        cx,cy,cz=(mount[k] for k in ("camera_x_m","camera_y_m","camera_height_m"))
        def render(d,person_y,axle):
            # Floor, back wall, and side walls. The camera follows the simulated
            # wheel pair; axle odometry estimates never feed this renderer.
            a_x,a_y,theta=axle
            co,si=np.cos(theta),np.sin(theta)
            ox,oy=a_x+co*cx-si*cy,a_y+si*cx+co*cy
            dx,dy,dz=np.moveaxis(d,-1,0)
            dx,dy=co*dx-si*dy,si*dx+co*dy
            z=np.full(dx.shape,np.inf)
            for axis,offset in ((dz,-cz),(dx,8-ox),(dy,1.8-oy),(dy,-1.8-oy)):
                dist=np.divide(offset,axis,out=np.full_like(axis,np.inf),where=np.abs(axis)>1e-8)
                z=np.minimum(z,np.where(dist>.01,dist,np.inf))
            zp=(5.55-ox)/dx
            person=(zp>0)&(zp<z)&(abs(oy+dy*zp-person_y)<.23)&(cz+dz*zp>0)&(cz+dz*zp<1.78)
            z[person]=zp[person]
            point=np.stack((ox+dx*z,oy+dy*z,cz+dz*z),axis=2)
            return z,point,person
        class SyncMapper(DelayedMapper):
            def __init__(self):
                super().__init__()
                self.actual=LocalMapper(mount,clock=clock)
                self.work_ms=0.
            def submit(self,packet):
                tick=time.perf_counter()
                self.result=self.actual.process(packet)
                self.work_ms=(time.perf_counter()-tick)*1000
                return True
        clock=Clock()
        hub=LiveSensorHub(mount,clock)
        hub.calibration(binding)
        hub.operator(None)
        mapper,log,stop=SyncMapper(),Trace(),threading.Event()
        motor=Motor(clock)
        model=WheelModel(.816814,1.,1.,80)
        config=SimpleNamespace(max_rpm=80,acceleration_rpm_s=80,deceleration_rpm_s=120)
        with tempfile.TemporaryDirectory() as tmp:
            nav=Navigation(hub,mount,log,tmp,mapper=mapper,graph=False,clock=clock,start_clear_m=start_clear)
            ctl=Executor(motor,model,config,nav,log,stop,MotionIntent,motion_since,clock=clock)
            motor.guard=ctl.guard
            nav.planner.warmup(ORIGIN,RESOLUTION)
            poses=[];actions=[];nearest=[];trace=[]
            axle=np.zeros(3)
            def advance():
                speed,yaw=model.motion(*motor.pair)
                delta=yaw*.05
                distance=speed*.05*np.sinc(delta/(2*np.pi))
                axle[0]+=distance*np.cos(axle[2]+delta/2)
                axle[1]+=distance*np.sin(axle[2]+delta/2)
                axle[2]+=delta
                clock.tick+=1
            for cap in range(1,126 if start_clear else 13):
                stamp=clock()
                py=.12*np.sin(cap*.3)
                depth,_,_=render(depth_rays,py,axle)
                _,world,person=render(raw_rays,py,axle)
                a,b,c=np.moveaxis(world,-1,0)
                # Textured static walls/floor; black-clothed person moves independently.
                gray=np.uint8(np.clip(120.+32*np.sin(22*a+7*c)+28*np.cos(17*b-11*c)
                                       +23*np.sin(39*b+15*a+21*c),0,255))
                gray[person]=26
                iy,ix=np.where(person)
                box=[float(ix.min()/gray.shape[1]),float(iy.min()/gray.shape[0]),
                     float((ix.max()+1)/gray.shape[1]),float((iy.max()+1)/gray.shape[0])]
                sensor_us=round(stamp*1e6)
                clocks=dict(capture_generation=1,source_monotonic=stamp,color_capture_monotonic=stamp,
                            depth_capture_monotonic=stamp,timestamp_source="color:global,depth:global",
                            color_device_us=sensor_us,depth_device_us=sensor_us)
                hub.image(cap,stamp,1,gray)
                hub.depth(stamp,1,np.rint(depth*1000).astype(np.uint16),clocks)
                person_meta=dict(capture_id=cap,captured_at=stamp,track_id=4,session_id=11,binding=2,
                                 detected=True,provisional=False,status="following",appearance_status="trusted",bbox=box)
                hub.target(person_meta,[dict(track_id=4,ambiguous=False,bbox=box,confidence=1.)])
                hub.infrared(None,stamp)
                nav.step();ctl.feedback();ctl.tick()
                obs=mapper.result
                if obs.pose is not None:
                    poses.append(obs.pose)
                    actions.append(nav.route.plan.action if nav.route else None)
                    index=np.argwhere(obs.grid[78:82]==0)
                    if len(index):
                        nearest.append(ORIGIN[0]+index[:,1].min()*RESOLUTION)
                trace.append(dict(cap=cap,axle=tuple(axle),pose=obs.pose,quality=obs.quality,
                    plan=nav.route.plan.action if nav.route else None,
                    reason=next(fields["reason"] for kind,fields in reversed(log.rows) if kind=="attue_tick"),
                    target=nav.route.plan.target_id if nav.route else None,
                    start_cells=nav.start_cells,source_free=obs.source_free_recovered,rpm=motor.pair,
                    mapping_work_ms=mapper.work_ms,dynamic_cells=int(obs.dynamic.sum()),color_exposure_s=stamp))
                advance()
                # 10 Hz raw cameras, 20 Hz feedback and control between frames.
                hub.infrared(None,clock());nav.step();ctl.feedback();ctl.tick();advance()
                if axle[0]>2.75:
                    break
            stop.set();hub.infrared(None,clock());nav.step();ctl.feedback();ctl.tick()
            nav.close()
        return trace,nearest,motor.commands

    def test_real_mount_rendered_room_localization_and_cold_start(self):
        trace,nearest,commands=self.rendered_room(0.)
        self.assertEqual(sum(r["pose"] is not None for r in trace),11)
        self.assertLess(np.linalg.norm(np.array(trace[-1]["pose"][:2])-trace[-1]["axle"][:2]),.16)
        self.assertTrue(nearest)
        self.assertGreater(min(nearest),1.90)
        self.assertTrue(any(min(r["rpm"])>0 and r["start_cells"]==0 for r in trace))
        self.assertTrue(any(not i.stop for i in commands))
        self.assertTrue(commands[-1].stop)

    def test_rendered_motion_handoff_after_confirmed_start(self):
        trace,nearest,commands=self.rendered_room(1.25)
        self.assertGreater(sum(not i.stop for i in commands),4)
        self.assertGreater(sum(r["source_free"]>0 for r in trace),4)
        self.assertGreater(trace[-1]["axle"][0],2.50,trace[-5:])
        outside=[r for r in trace if r["axle"][0]>2.45]
        self.assertTrue(any(r["start_cells"]==0 and min(r["rpm"])>0 for r in outside),outside)
        self.assertLess(np.linalg.norm(np.array(trace[-1]["pose"][:2])-trace[-1]["axle"][:2]),.16)

    def test_pending_new_maps_keep_route_and_new_contact_age_interrupt_revoke_it(self):
        sys.path.insert(0,str(LEGACY))
        try:
            from continuous_follow.navigation_runtime import WheelModel, motion_since
            from continuous_follow.types import MotionIntent
        finally:
            sys.path.remove(str(LEGACY))
        clock=Clock()
        hub,mapper,log,stop=FakeHub(),DelayedMapper(),Trace(),threading.Event()
        motor=Motor(clock)
        model=WheelModel(.816814,1.,1.,80)
        config=SimpleNamespace(max_rpm=80,acceleration_rpm_s=80,deceleration_rpm_s=120)
        with tempfile.TemporaryDirectory() as out:
            nav=Navigation(hub,MOUNT,log,out,mapper=mapper,graph=False,clock=clock)
            ctl=Executor(motor,model,config,nav,log,stop,MotionIntent,motion_since,clock=clock)
            motor.guard=ctl.guard
            nav.planner.warmup(ORIGIN,RESOLUTION)
            grids={}
            def offer(cap, obstacle=False):
                grid=np.zeros(GRID_SHAPE,np.int8)
                # Gray areas change every frame on either side of the swept chassis.
                start=41 if cap%2 else 110
                grid[start:start+6,26:39]=-1
                if obstacle:
                    col=int(np.floor((1.10-ORIGIN[0])/RESOLUTION))
                    grid[78:82,col]=1
                stamp=clock()
                grids[cap]=(stamp,grid)
                frame=SimpleNamespace(camera_generation=1,cap=cap)
                person=Person(cap,1,stamp,stamp,IDENTITY,(3.2,0.),"metric",(),stamp,stamp)
                hub.batch=SensorBatch((frame,),(person,),(),())
            def publish(cap):
                stamp,grid=grids[cap]
                mapper.result=MappingResult(cap,1,1,1000000+cap*50000,1000000+cap*50000,
                    stamp,stamp,clock(),(0.,0.,0.),(0.,0.,0.),"tracking","simulated",80,.2,.1,
                    grid,grid.copy(),np.zeros(GRID_SHAPE,bool))
            def run_tick():
                nav.step()
                ctl.feedback()
                ctl.tick()
                tick=next(fields for kind,fields in reversed(log.rows) if kind=="attue_tick")
                clock.tick+=1
                return tick

            run_tick()                            # initial STOP, pre-map physical reading
            offer(1);publish(1);first=run_tick()
            self.assertGreater(min(first["left_rpm"],first["right_rpm"]),0,first)
            offer(2);pending=run_tick()           # new image is computing for 50 ms
            self.assertEqual(pending["cap"],1)
            self.assertGreater(min(pending["left_rpm"],pending["right_rpm"]),0,pending)
            publish(2);alternate=run_tick()       # opposite gray area is outside swept footprint
            self.assertEqual(alternate["cap"],2)
            self.assertGreater(min(alternate["left_rpm"],alternate["right_rpm"]),0,alternate)
            offer(3,obstacle=True);run_tick()
            publish(3);contact=run_tick()
            self.assertEqual((contact["left_rpm"],contact["right_rpm"]),(0,0))
            self.assertGreater(hub.readings[-1][0]["left_rpm"],0)
            self.assertTrue(motor.commands[-1].stop)
            offer(4);publish(4);restart=run_tick()
            self.assertGreater(min(restart["left_rpm"],restart["right_rpm"]),0,restart)
            offer(5);publish(5);steady=run_tick()
            self.assertGreater(min(steady["left_rpm"],steady["right_rpm"]),0,steady)
            offer(6);pending=run_tick()           # never publish this map
            self.assertGreater(pending["left_rpm"],0)
            source_deadline=nav.route.plan.valid_until
            deadline=ctl.execution.expires_at
            self.assertGreater(deadline,source_deadline)
            crossed_source=False
            while clock()<deadline+.06:
                moment=clock()
                tick=run_tick()
                if source_deadline<=moment and not crossed_source:
                    self.assertGreater(min(tick["left_rpm"],tick["right_rpm"]),0)
                    crossed_source=True
                if moment>=deadline:
                    self.assertEqual((tick["left_rpm"],tick["right_rpm"]),(0,0))
            self.assertTrue(crossed_source)
            offer(7);publish(7);restart=run_tick()
            self.assertGreater(restart["left_rpm"],0,restart)
            stop.set()
            interrupted=run_tick()
            self.assertEqual(interrupted["reason"],"requested")
            self.assertTrue(motor.commands[-1].stop)
            self.assertGreater(hub.readings[-1][0]["left_rpm"],0)
            stopped=run_tick()
            self.assertEqual(hub.readings[-1][0]["left_rpm"],0)
            self.assertEqual((stopped["left_rpm"],stopped["right_rpm"]),(0,0))
            for intent in motor.commands:
                if not intent.stop:
                    self.assertLess(intent.issued_at,intent.expires_at)
            self.assertEqual(len(hub.readings),clock.tick)
            self.assertTrue(np.allclose(np.diff([r["timestamp"] for r,_ in hub.readings]),.05))
            nav.close()


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--render-report":
        trial=LivePipelineTest()
        cases=[]
        for clear in (0.,1.25):
            trace,nearest,commands=trial.rendered_room(clear)
            end=trace[-1]
            cases.append(dict(start_clear_m=clear,frames=len(trace),
                valid_poses=sum(r["pose"] is not None for r in trace),
                forward_ticks_at_capture=sum(min(r["rpm"])>0 for r in trace),
                source_free_frames=sum(r["source_free"]>0 for r in trace),
                unsupported_by_start_zone_forward=[r["cap"] for r in trace
                    if min(r["rpm"])>0 and r["start_cells"]==0 and r["axle"][0]>2.45],
                first_nonzero=next((r["cap"] for r in trace if any(r["rpm"])),None),
                final_pose_xy_error_m=float(np.linalg.norm(np.array(end["pose"][:2])-end["axle"][:2])),
                nearest_measured_front_floor_m=min(nearest),
                mapping_work_ms_p50_p95=np.percentile([r["mapping_work_ms"] for r in trace],[50,95]).tolist(),
                trace=trace))
        Path(sys.argv[2]).write_text(json.dumps(dict(
            method="Synthetic textured room, moving black person, original Gemini 335 intrinsics and install; "
            "10Hz RGB-D, accepted deterministic synthetic identity, physical actuator simulated from "
            "issued wheel RPM using the board wheel model, control/feedback 20Hz on a simulated clock. "
            "Real source and planner code. No detector, device, vehicle trial or measured pilot latency.",
            cases=cases),indent=2,allow_nan=False)+"\n",encoding="utf-8")
    else:
        unittest.main()

