"""ATTUE's rigid transform convention: T_parent_from_child, metres, right handed."""
from dataclasses import dataclass
import math

import numpy as np


POLICY = 'exposure_scoped_tf_v1'
BASE = 'base_link'
COLOR = 'camera_color_optical'
NATIVE_DEPTH = 'camera_depth_native_optical'
GYRO = 'imu_gyro_raw'
ACCEL = 'imu_accel_raw'


def odom_frame_id(epoch):
    return f'local-odom-g{epoch[0]}-e{epoch[1]}'


def optical_rotation(pitch_deg, roll_deg):
    """Native optical right/down/forward -> axle forward/left/up."""
    pitch,roll=np.deg2rad([pitch_deg,roll_deg])
    cp,sp,cr,sr=math.cos(pitch),math.sin(pitch),math.cos(roll),math.sin(roll)
    return np.array([[0.,-sp,cp],[-cr,sr*cp,sr*sp],[-sr,-cr*cp,-cr*sp]])


def apply_planar(pose, xy):
    x,y,yaw=pose
    u,v=xy
    c,s=math.cos(yaw),math.sin(yaw)
    return x+c*u-s*v,y+s*u+c*v


def compose_planar(a,b):
    x,y=apply_planar(a,b[:2])
    return x,y,a[2]+b[2]


def inverse_planar(pose):
    x,y,yaw=pose
    c,s=math.cos(yaw),math.sin(yaw)
    return -c*x-s*y,s*x-c*y,-yaw


@dataclass(frozen=True)
class RigidEdge:
    parent: str
    child: str
    rotation: tuple
    translation_m: tuple

    def __post_init__(self):
        r=np.asarray(self.rotation,dtype=np.float64).reshape((3,3))
        t=np.asarray(self.translation_m,dtype=np.float64)
        if (not self.parent or not self.child or self.parent==self.child or t.shape!=(3,)
                or not np.isfinite(t).all() or not np.isfinite(r).all()
                or not np.allclose(r.T@r,np.eye(3),rtol=0.,atol=1e-4)
                or abs(np.linalg.det(r)-1.)>1e-4):
            raise ValueError('invalid right-handed rigid edge')
        object.__setattr__(self,'rotation',tuple(tuple(map(float,row)) for row in r))
        object.__setattr__(self,'translation_m',tuple(map(float,t)))

    def matrix(self):
        result=np.eye(4)
        result[:3,:3],result[:3,3]=self.rotation,self.translation_m
        return result


def camera_mount_edge(values):
    x,y,z,pitch,roll=values
    return RigidEdge(BASE,COLOR,optical_rotation(pitch,roll),(x,y,z))


def _sdk_edge(child,metadata):
    t=np.asarray(metadata['translation_mm'],dtype=np.float64)
    if t.shape!=(3,) or np.linalg.norm(t)>500.:
        raise ValueError('invalid Gemini sensor lever arm')
    return RigidEdge(COLOR,child,metadata['rotation'],t*.001)


@dataclass(frozen=True)
class TransformTree:
    """Immutable connected tree; dynamic root is valid at exactly one exposure."""
    generation: int | None
    root: str
    edges: tuple
    session_id: str | None = None
    epoch: tuple | None = None
    source_cap: int | None = None
    exposure_s: float | None = None

    def __post_init__(self):
        edges=tuple(self.edges)
        parents={edge.child:edge.parent for edge in edges}
        if len(parents)!=len(edges) or self.root in parents:
            raise ValueError('a frame must have exactly one parent')
        for frame in parents:
            seen=set()
            while frame!=self.root:
                if frame in seen or frame not in parents:
                    raise ValueError('disconnected or cyclic transform tree')
                seen.add(frame)
                frame=parents[frame]
        object.__setattr__(self,'edges',edges)

    def edge(self, child):
        return next((e for e in self.edges if e.child==child),None)

    def lookup(self,target,source,*,session_id=None,epoch=None,exposure_s=None):
        """Express a point from source in target; no stale/cross-epoch lookup."""
        if self.epoch is not None and (session_id,epoch,exposure_s)!=(self.session_id,self.epoch,self.exposure_s):
            raise ValueError('transform lookup does not match the exposure scope')
        def from_root(frame):
            total=np.eye(4)
            while frame!=self.root:
                edge=self.edge(frame)
                if edge is None:
                    raise ValueError(f'no calibrated transform for {frame}')
                total=edge.matrix()@total
                frame=edge.parent
            return total
        return np.linalg.solve(from_root(target),from_root(source))

    def at_odometry(self,session_id,epoch,source_cap,exposure_s,pose):
        if (self.root!=BASE or epoch[0]!=self.generation or not session_id
                or not math.isfinite(exposure_s) or exposure_s<0):
            raise ValueError('invalid odometry transform scope')
        x,y,yaw=pose
        c,s=math.cos(yaw),math.sin(yaw)
        root=odom_frame_id(epoch)
        edge=RigidEdge(root,BASE,((c,-s,0.),(s,c,0.),(0.,0.,1.)),(x,y,0.))
        return TransformTree(self.generation,root,(edge,*self.edges),session_id,tuple(epoch),source_cap,exposure_s)

    def payload(self):
        return dict(policy=POLICY,root=self.root,camera_generation=self.generation,session_id=self.session_id,
            epoch=self.epoch,source_cap=self.source_cap,exposure_s=self.exposure_s,
            edges=[dict(parent=e.parent,child=e.child,rotation=e.rotation,translation_m=e.translation_m)
                   for e in self.edges])


def sensor_tree(mount_edge,generation,binding,imu=None):
    """The registered depth image already uses COLOR. Native depth uses its edge once."""
    edges=[mount_edge]
    serial=(binding.get('device') or {}).get('serial')
    native=binding.get('native_depth_binding')
    if native is not None:
        if (native.get('calibration_valid') is not True or not serial
                or (native.get('device') or {}).get('serial')!=serial):
            raise ValueError('native depth calibration does not match the active camera')
        try:
            edges.append(_sdk_edge(NATIVE_DEPTH,native['depth_to_color_extrinsics']))
        except (KeyError,TypeError,ValueError) as exc:
            raise ValueError('invalid native depth-to-color calibration') from exc
    if (imu and serial and imu.get('serial')==serial and imu.get('valid') is True
            and imu.get('rotation_order')=='row_major_3x3' and imu.get('translation_unit')=='mm'
            and imu.get('direction')=='source_IMU_profile_to_target_active_COLOR_profile'):
        for kind,child,units in (('gyro',GYRO,'rad/s'),('accel',ACCEL,'m/s^2')):
            data=(imu.get('sensors') or {}).get(kind) or {}
            if data.get('valid') is True and imu.get(kind+'_unit')==units:
                try:
                    edges.append(_sdk_edge(child,data))
                except (KeyError,TypeError,ValueError):
                    # No identity fallback for an optional missing IMU calibration.
                    pass
    return TransformTree(generation,BASE,tuple(edges))


def validate_wheel_axes(model):
    forward,straight_yaw=model.motion(1.,1.)
    pivot,left_yaw=model.motion(-1.,1.)
    reverse,right_yaw=model.motion(1.,-1.)
    if (not all(map(math.isfinite,(forward,straight_yaw,pivot,left_yaw,reverse,right_yaw)))
            or not (forward>0 and left_yaw>0 and right_yaw<0)
            or max(abs(straight_yaw),abs(pivot),abs(reverse))>1e-9):
        raise ValueError('normalized wheels do not follow base_link forward/left convention')


def route_frame_matches(route,session_id,epoch):
    """O(1) consumer validation; never project images or construct matrices here."""
    plan,obs=route.plan,route.observation
    tf=getattr(route,'tf',None)
    return (tf is not None and epoch is not None and tf.session_id==session_id
            and tf.epoch==plan.epoch==epoch==(getattr(obs,'camera_generation',None),getattr(obs,'epoch',None))
            and tf.source_cap==plan.cap==getattr(obs,'cap',None)
            and tf.exposure_s==plan.map_stamp==getattr(obs,'depth_exposure_s',None)
            and tf.root==plan.frame_id==odom_frame_id(epoch))