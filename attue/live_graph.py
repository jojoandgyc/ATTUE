"""Incremental RGB-D keyframe graph and bounded static hints in its own process.

The map and its SE(3) corrections never overwrite odometry or write to a motor
channel. Optional planning consumers explicitly check snapshot frame identity.
T_A_from_B maps homogeneous column coordinates from B into A.
"""
from dataclasses import dataclass, replace
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty, Full
import time

import numpy as np

from .map_snapshot import MapSnapshot, from_keyframes


@dataclass
class Observation:
    cap: int
    epoch: tuple
    device_us: int
    depth_us: int
    stamp: float
    axle_pose: tuple
    image: np.ndarray
    depth: np.ndarray
    boxes: tuple
    binding: dict


def camera_pose(axle_pose,mount):
    from . import perception as pc
    xyz=pc._mount_parameters(mount)
    camera=np.eye(4)
    camera[:3,3]=xyz[:3]
    camera[:3,:3]=pc._rotation(*xyz[3:])
    x,y,yaw=axle_pose
    c,s=math.cos(yaw),math.sin(yaw)
    base=np.array(((c,-s,0,x),(s,c,0,y),(0,0,1,0),(0,0,0,1.)),float)
    return base @ camera


def atomic_json(path,data):
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(data,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


class _Incremental:
    def __init__(self,output,mount,max_keyframes):
        import cv2
        self.output,self.mount,self.capacity=Path(output),mount,max_keyframes
        self.orb=cv2.ORB_create(nfeatures=1100,fastThreshold=12)
        self.epoch=None
        self.submap=0
        self.cal=None
        self.frames=[]
        self._atlas=None

    def _begin(self,epoch):
        self.checkpoint()
        # Only the immediately preceding submap is eligible. Retain at most
        # the configured bounded keyframe count in its proved world frame.
        atlas=None
        if self.frames:
            scope=(self.output.name,self.folder.name,self.frame_id,self.epoch[0],tuple(self.epoch))
            atlas=dict(scope=scope,K=self.K.copy(),cal=self.cal,frames=tuple(
                replace(frame,pose=self.world_alignment@pose)
                for frame,pose in zip(self.frames[-120:],self.poses[-120:])))
        self.epoch=epoch
        self.submap+=1
        self.folder=self.output/f"g{epoch[0]}-e{epoch[1]}-sub{self.submap}"
        self.folder.mkdir()
        self.frames=[];self.initial=[];self.poses=[];self.edges=[];self.loops=[]
        self.travel=[];self.distance=0.;self.prev_position=None;self.last_seen=None
        self.correction=np.eye(4);self.optimizer=None;self.cal=None
        self._atlas=atlas
        self.frame_id=self.folder.name
        self.world_alignment=np.eye(4)
        self.submap_link=None
        self.link_status="insufficient_keyframes"
        self._link_trials=0
        self._link_query_counts=set()

    def _try_submap_link(self):
        """At most three two-way RGB-D verification trials, off the local path."""
        atlas=self._atlas
        if (self.submap_link is not None or atlas is None or len(self.frames) not in (2,3,4)
                or self._link_trials>=3 or len(self.frames) in self._link_query_counts):
            return
        if (atlas["scope"][3]!=self.epoch[0] or not np.allclose(atlas["K"],self.K,atol=1e-8)
                or atlas["cal"] is not None and self.cal is not None and atlas["cal"]!=self.cal):
            self.link_status="incompatible_camera"
            return
        self._link_trials+=1
        self._link_query_counts.add(len(self.frames))
        try:
            from .submap_link import link_submap
            result=link_submap(atlas["frames"],self.frames,self.K,max_queries=3)
        except (ValueError,RuntimeError,TypeError,np.linalg.LinAlgError):
            self.link_status="link_verification_failed"
            return
        self.link_status=result.status
        if result.status=="localized":
            from .map_snapshot import rigid_transform
            transform=rigid_transform(result.map_from_new_odom)
            self.world_alignment=transform@np.linalg.inv(self.correction)
            self.frame_id=atlas["scope"][2]
            self.submap_link=result

    def _continuity(self):
        link=self.submap_link
        return dict(continuity_verified=link is not None,
            reference_scope=self._atlas["scope"] if link is not None else None,
            reference_caps=link.reference_caps if link is not None else (),
            query_caps=link.query_caps if link is not None else (),link_status=self.link_status)

    def _features(self,p):
        import cv2
        from . import perception as pc
        from experimental.slam import graph
        geom=pc.camera_geometry(p.binding,p.depth.shape)
        if self.cal is None:
            self.cal=geom
            self.K=geom.matrix();self.K[:2]/=2.
            self.xy=cv2.initUndistortRectifyMap(self.K,np.array(geom.distortion),None,self.K,
                                                (geom.width//2,geom.height//2),cv2.CV_32FC1)
        if self.cal!=geom:
            raise ValueError("intrinsics changed inside one camera generation")
        image=p.image
        if image.ndim==3:
            image=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        if image.dtype!=np.uint8 or p.depth.dtype!=np.uint16 or tuple(2*n for n in image.shape)!=p.depth.shape:
            raise ValueError("expected original matched RGB and registered millimetre depth")
        mask=np.full(image.shape,255,np.uint8)
        h,w=mask.shape
        for box in p.boxes:
            x,y,r,b=box
            if not (0<=x<r<=1 and 0<=y<b<=1):
                raise ValueError("invalid person mask box")
            cv2.rectangle(mask,(int(w*x)-5,int(h*y)-5),(math.ceil(r*w)+5,math.ceil(b*h)+5),0,-1)
        uv,points,desc=graph.extract(image,p.depth,mask,self.xy,self.K,self.orb)
        return graph.Frame(p.cap,p.device_us,uv,points,desc,graph.signature(desc),camera_pose(p.axle_pose,self.mount))

    def observe(self,p):
        from experimental.slam import graph
        if self.epoch!=p.epoch or len(self.frames)>=self.capacity:
            self._begin(p.epoch)
        if self.last_seen is not None and (p.cap<=self.last_seen[0] or p.device_us<=self.last_seen[1]):
            return dict(status="unordered",cap=p.cap)
        self.last_seen=(p.cap,p.device_us)
        cam=camera_pose(p.axle_pose,self.mount)
        if self.prev_position is not None:
            self.distance+=float(np.linalg.norm(cam[:3,3]-self.prev_position))
        self.prev_position=cam[:3,3].copy()
        if self.frames:
            dt=(p.device_us-self.frames[-1].device_us)*1e-6
            dp,da=graph.pose_delta(self.frames[-1].pose,cam)
            if dt<.30 or (dt<1.5 and dp<.15 and da<8.):
                return dict(status="between_keyframes",cap=p.cap)
        frame=self._features(p)
        if len(frame.descriptors)<24:
            return dict(status="insufficient_static_features",cap=p.cap,features=len(frame.points))
        j=len(self.frames); raw=frame.pose; loop=None
        candidates=[i for i,old in enumerate(self.frames) if
                    graph.seconds(old,frame)>=5. and self.distance-self.travel[i]>=1.]
        match=graph.best_verified(self.frames,frame,candidates,self.K) if candidates else None
        if j:
            self.edges.append((j-1,j,np.linalg.inv(self.initial[-1])@raw,"odom"))
        self.frames.append(frame);self.initial.append(raw);self.poses.append(self.correction@raw)
        self.travel.append(self.distance)
        optimization_error=None
        if match is not None:
            i,relative,metrics=match
            factor=(i,j,relative,"visual")
            try:
                solved,stats=graph.optimise(self.initial,self.edges+[factor])
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                optimization_error=str(exc)
            else:
                self.edges.append(factor);self.poses=list(solved);self.optimizer=stats
                self.correction=solved[-1]@np.linalg.inv(raw)
                direct=float(np.linalg.norm(relative[:3,3]))
                excursion=max(np.linalg.norm(q[:3,3]-self.initial[i][:3,3]) for q in self.initial[i:])
                loop=dict(reference=self.frames[i].cap,query=frame.cap,**metrics,
                          T_reference_from_query=relative.tolist(),travel_m=self.travel[j]-self.travel[i],
                          verified_separation_m=direct,odom_camera_excursion_m=float(excursion),
                          spatial_revisit=bool(direct<=1. and excursion>=direct+.65))
                self.loops.append(loop)
        prior_link=self.submap_link
        self._try_submap_link()
        linked_now=prior_link is None and self.submap_link is not None
        correction=self.world_alignment@self.correction
        summary=dict(status="keyframe",cap=p.cap,epoch=p.epoch,stamp=p.stamp,color_device_us=p.device_us,
                     depth_device_us=p.depth_us,frame_id=self.frame_id,submap_id=self.folder.name,
                     map_directory=str(self.folder),
                     keyframes=len(self.frames),static_features=len(frame.points),person_boxes=len(p.boxes),
                     visual_edges=len(self.loops),spatial_revisits=sum(v["spatial_revisit"] for v in self.loops),
                     T_map_from_odom=correction.tolist(),loop=loop,optimization_error=optimization_error,
                     observation_only=True,**self._continuity())
        with (self.folder/"updates.jsonl").open("a",encoding="utf-8") as log:
            log.write(json.dumps(summary,allow_nan=False)+"\n")
        atomic_json(self.output/"latest.json",summary)
        if j==0 or loop or linked_now or len(self.frames)%8==0:
            self.checkpoint()
        return summary

    def checkpoint(self):
        if not self.frames:
            return
        from experimental.slam import graph
        temp=self.folder/"map.tmp.npz"
        poses=np.asarray([self.world_alignment@pose for pose in self.poses])
        graph.save_map(temp,self.frames,poses,self.K,self.folder.name)
        temp.replace(self.folder/"map.npz")
        graphfile=dict(observation_only=True,epoch=self.epoch,frame_id=self.frame_id,submap_id=self.folder.name,
                       caps=[f.cap for f in self.frames],T_map_from_camera=[p.tolist() for p in poses],
                       T_odom_from_camera=[p.tolist() for p in self.initial],optimizer=self.optimizer,
                       edges=[dict(i=i,j=j,kind=k,T_i_from_j=m.tolist()) for i,j,m,k in self.edges],
                       visual_constraints=self.loops,
                       T_map_from_odom=(self.world_alignment@self.correction).tolist(),**self._continuity())
        atomic_json(self.folder/"graph.json",graphfile)

    def snapshot(self, packet, published_at):
        """Build on the isolated producer from memory; no consumer loads files."""
        frames=list(self.frames[-120:])
        poses=[self.world_alignment@pose for pose in self.poses[-120:]]
        if self.submap_link is not None:
            # Include bounded old positive surface knowledge after (and only
            # after) geometric proof. No sparse gap becomes free space.
            atlas=list(self._atlas["frames"][-60:])
            frames=atlas+frames[-60:]
            poses=[frame.pose for frame in atlas]+poses[-60:]
        return from_keyframes(frames, poses,
            session_id=self.output.name, submap_id=self.folder.name, epoch=self.epoch,
            source_stamp=packet.stamp, published_at=published_at,
            correction=self.world_alignment@self.correction,visual_edges=len(self.loops),
            frame_id=self.frame_id,revision=len(self.frames),**self._continuity())


def _worker(inbox,outbox,out,mount,limit):
    def report(status):
        try:
            outbox.put_nowait(status)
        except Full:
            try:
                outbox.get_nowait();outbox.put_nowait(status)
            except (Empty,Full):
                pass
    try:
        if hasattr(os,"nice"):
            os.nice(8)
        for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
            os.environ[key]="1"
        import cv2
        cv2.setNumThreads(1);cv2.setRNGSeed(17)
        # NumPy may already be imported by spawn before the worker entry point.
        try:
            from threadpoolctl import threadpool_limits
            threadpool_limits(limits=1)
        except ImportError:
            pass
        root=Path(out)
        root.mkdir(parents=True,exist_ok=True)
        session=root/f"session-{time.time_ns()}-{os.getpid()}"
        session.mkdir()
        backend=_Incremental(session,mount,limit)
        report(dict(status="started",session=str(session),observation_only=True))
        while True:
            packet=inbox.get()
            if packet is None:
                break
            try:
                result=backend.observe(packet)
            except (ValueError,RuntimeError,cv2.error,np.linalg.LinAlgError) as exc:
                result=dict(status="frame_rejected",cap=packet.cap,reason=str(exc))
            if backend.epoch is not None:
                result["_map_scope"]=(backend.output.name,backend.folder.name,backend.epoch)
            if result.get("status")=="keyframe":
                try:
                    result["_map_snapshot"]=backend.snapshot(packet,time.monotonic())
                except (ValueError,TypeError,np.linalg.LinAlgError) as exc:
                    # Optional graph hints cannot break the existing local map
                    # or normal following when a snapshot fails validation.
                    result["snapshot_error"]=str(exc)
            report(result)
        backend.checkpoint()
        report(dict(status="closed",session=str(session),observation_only=True))
    except Exception as exc:
        report(dict(status="fault",reason=str(exc),observation_only=True))
        raise


class LiveGraph:
    """One bounded asynchronous observation stream with no control callbacks.

    Submit the immutable matched MappingInput/MappingResult. A missing person
    observation skips the frame; an explicit empty box list is valid. If busy
    the graph drops an incoming frame rather than delaying the local worker.
    """
    def __init__(self,output_dir,mount,*,max_keyframes=120,queue_size=1):
        if max_keyframes<3 or queue_size<1:
            raise ValueError("invalid keyframe capacity or queue size")
        self.output,self.mount,self.limit=str(output_dir),dict(mount),max_keyframes
        self._ctx=mp.get_context("spawn")
        self._input=self._ctx.Queue(queue_size);self._output=self._ctx.Queue(8)
        self._process=None;self._closed=False;self._last=None
        self._latest_snapshot=None;self._snapshot_scope=None
        self.accepted=self.busy=self.rejected=0

    def start(self):
        if self._closed:
            raise RuntimeError("closed graph")
        if self._process is None:
            self._process=self._ctx.Process(target=_worker,args=(self._input,self._output,self.output,self.mount,
                                                                self.limit),name="attue-global-map",daemon=True)
            self._process.start()
        return self

    def submit(self,p,m):
        if (self._closed or self._process is None or not self._process.is_alive()
                or p is None or m is None or m.quality!="tracking" or m.color_pose is None or p.person_boxes is None):
            self.rejected+=1
            return False
        fields=("cap","camera_generation","color_device_us","depth_device_us","color_exposure_s","depth_exposure_s")
        if (any(getattr(p,key)!=getattr(m,key) for key in fields)
                or abs(p.color_device_us-p.depth_device_us)>4000 or
                not all(math.isfinite(v) for v in (*m.color_pose,p.color_exposure_s,p.depth_exposure_s))):
            self.rejected+=1
            return False
        key=(int(p.camera_generation),int(m.epoch),int(p.cap))
        if self._last is not None and key<=self._last:
            self.rejected+=1
            return False
        image=p.image[::2,::2] if p.image.shape[:2]==p.depth_mm.shape else p.image
        packet=Observation(p.cap,key[:2],p.color_device_us,p.depth_device_us,p.color_exposure_s,
                           tuple(m.color_pose),image,p.depth_mm,tuple(p.person_boxes),p.binding)
        try:
            self._input.put_nowait(packet)
        except Full:
            self.busy+=1
            return False
        except (ValueError,OSError):
            self.rejected+=1
            return False
        self._last=key;self.accepted+=1
        return True

    def poll(self):
        if self._closed:
            return None
        last=None
        try:
            while True:
                last=self._output.get_nowait()
                scope=last.pop("_map_scope",None)
                if scope is not None and scope!=self._snapshot_scope:
                    self._snapshot_scope=scope
                    self._latest_snapshot=None
                snapshot=last.pop("_map_snapshot",None)
                if isinstance(snapshot,MapSnapshot):
                    # Every message is consumed, even when the caller only
                    # receives the last diagnostic status of this drain.
                    if (snapshot.session_id,snapshot.submap_id,snapshot.epoch)==self._snapshot_scope:
                        self._latest_snapshot=snapshot
        except Empty:
            pass
        if last is None and self._process is not None and self._process.exitcode not in (None,0):
            return dict(status="fault",exit_code=self._process.exitcode,observation_only=True)
        return last

    def latest_snapshot(self):
        """Return the cached immutable snapshot; call poll() to drain new input.

        This is a pointer read: no optimizer, queue wait, map file load or local
        control callback runs here. The caller must match generation/epoch and
        the complete session/submap identity before reusing a stored map goal.
        """
        return self._latest_snapshot

    def close(self,timeout=4.):
        if self._closed:
            return
        self._closed=True
        self._latest_snapshot=None
        end=time.monotonic()+max(0.,float(timeout))
        if self._process is not None and self._process.is_alive():
            try:
                self._input.put(None,timeout=max(0.,end-time.monotonic()))
            except Full:
                pass
            # Drain observer notifications so the child's Queue feeder can exit.
            while self._process.is_alive() and time.monotonic()<end:
                try:
                    self._output.get(timeout=min(.05,max(0.,end-time.monotonic())))
                except Empty:
                    pass
                self._process.join(0)
            if self._process.is_alive():
                self._process.terminate();self._process.join(.5)
        for q in (self._input,self._output):
            q.cancel_join_thread();q.close()


def replay(run,trajectory,output):
    """Exercise the spawned live graph on original RGB-D; pace only this file reader."""
    from types import SimpleNamespace
    from . import perception as pc
    from .evidence_map import factory
    from .field_view import image_at
    from .history_replay import planar_metadata, recorded_inputs
    from .live_mapping import MappingInput
    meta,anchors,rot,_=planar_metadata(run,trajectory)
    pairs,_,_=recorded_inputs(run,meta,rot)
    sensor=factory(run);states=[];mode=None
    generation=meta["camera_generation"]
    rejected_mask=0
    try:
        for us,cap,host,epoch,pose in anchors:
            pair=pairs.get(cap)
            if pair is None or pair.color_us!=us or pair.color_host!=host:
                continue
            rec=sensor.records.get((generation,pair.pair_host))
            if not rec or rec[0] is None:
                continue
            rec=rec[0]; binding=rec["camera_binding"]
            key=(generation,pair.pair_host,pair.color_us,pair.depth_us)
            ready=sensor.pairs.get(key)
            if ready is None:
                continue
            boxes,box_cap=sensor.boxes(SimpleNamespace(camera_generation=generation,cap=cap,
                                                      pair_host_s=pair.pair_host),ready)
            if box_cap is None:
                rejected_mask+=1
                continue
            if mode is None:
                mount=sensor.mounts[(generation,binding["device"]["serial"])]
                mode=LiveGraph(output,mount).start()
            p=MappingInput(cap,generation,us,pair.depth_us,host,pair.depth_host,
                           image_at(run,cap,generation),pc._read_depth(sensor.folder,rec),binding,tuple(boxes))
            m=SimpleNamespace(cap=cap,camera_generation=generation,epoch=epoch,color_pose=pose,quality="tracking",
                              color_device_us=us,depth_device_us=pair.depth_us,color_exposure_s=host,
                              depth_exposure_s=pair.depth_host)
            if not mode.submit(p,m):
                raise RuntimeError(f"failed to queue paced exact replay CAP{cap}")
            end=time.monotonic()+20.
            while True:
                status=mode.poll()
                if status and status.get("status")=="fault":
                    raise RuntimeError(str(status))
                if status and status.get("cap")==cap:
                    states.append(status)
                    break
                if time.monotonic()>=end:
                    raise RuntimeError(f"graph did not acknowledge CAP{cap}")
                time.sleep(.005)
    finally:
        if mode is not None:
            mode.close(15.)
    nodes=[s for s in states if s["status"]=="keyframe"]
    report=dict(replay_kind="paced file input, causal image masks and recorded planar OpenVINS exposure poses",
                run=run.name,segment=trajectory.name,accepted=len(states),mask_unavailable=rejected_mask,
                keyframes=len(nodes),visual_edges=sum(bool(s["loop"]) for s in nodes),
                spatial_revisits=sum(bool(s["loop"] and s["loop"]["spatial_revisit"]) for s in nodes),
                selection=[{k:v for k,v in s.items() if k not in ("T_map_from_odom",)} for s in states],
                observation_only=True)
    output.mkdir(parents=True,exist_ok=True)
    atomic_json(output/"replay.json",report)
    return {k:v for k,v in report.items() if k!="selection"}


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser(description="Replay the asynchronous global graph from recorded files")
    cli.add_argument("run",type=Path)
    cli.add_argument("trajectory",type=Path)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    print(json.dumps(replay(args.run,args.trajectory,args.output)))
