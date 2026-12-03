"""Optional exact contact kernels; one CDLL call releases the GIL per phase."""
import ctypes
import math
from pathlib import Path

import numpy as np


def _load():
    try:
        lib=ctypes.CDLL(str(Path(__file__).with_name('_contact_v1.so')))
        observe,output=lib.attue_contact_observe_v1,lib.attue_contact_output_v1
    except (AttributeError,OSError):
        return None,None
    def array(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype,flags=('C_CONTIGUOUS','ALIGNED'))
    codes,world,times,flags=array(np.int8),array(np.uint8),array(np.float64),array(np.bool_)
    observe.argtypes=[ctypes.c_int]*4+[codes,world,times,times,ctypes.c_double]
    output.argtypes=[ctypes.c_int]*4+[codes,world,times,flags]
    observe.restype=output.restype=ctypes.c_int
    return observe,output


observe_kernel,output_kernel=_load()


def _geometry(codes,world,origin,world_origin,resolution,pose):
    if (codes.ndim!=2 or world.ndim!=2 or not codes.size or not world.size
            or codes.dtype!=np.int8 or world.dtype!=np.uint8
            or not codes.flags.c_contiguous or not world.flags.c_contiguous
            or not codes.flags.aligned or not world.flags.aligned
            or max(*codes.shape,*world.shape)>2**31-1):
        return None
    geometry=np.asarray((*origin,resolution,*world_origin,*pose),dtype=np.float64)
    if geometry.shape!=(8,) or not np.isfinite(geometry).all() or resolution<=0:
        return None
    # NumPy's out-of-range float->int conversion is platform-specific. Keep
    # the original Python path for such numerical domains rather than making
    # the C backend introduce a new interpretation or an execution veto.
    limits=np.finfo(np.float64)
    if resolution<limits.tiny*16 or resolution>limits.max/16/max(*codes.shape,*world.shape):
        return None
    with np.errstate(over='ignore'):
        normalized=np.max(np.abs(geometry[[0,1,3,4,5,6]]))/resolution
    if normalized>2**40:
        return None
    return geometry


def observe(codes,world,measured_at,origin,world_origin,resolution,pose,stamp):
    if observe_kernel is None:
        return False
    try:
        if not math.isfinite(stamp):
            return False
    except (TypeError,ValueError):
        return False
    geometry=_geometry(codes,world,origin,world_origin,resolution,pose)
    if (geometry is None or measured_at.shape!=world.shape or measured_at.dtype!=np.float64
            or not measured_at.flags.c_contiguous or not measured_at.flags.aligned
            or not world.flags.writeable or not measured_at.flags.writeable
            or np.may_share_memory(codes,world) or np.may_share_memory(codes,measured_at)
            or np.may_share_memory(world,measured_at)):
        return False
    result=observe_kernel(*codes.shape,*world.shape,codes,world,measured_at,geometry,stamp)
    if result:
        raise RuntimeError('exact contact observe failed: '+str(result))
    return True


def output(codes,world,origin,world_origin,resolution,pose):
    if output_kernel is None:
        return None
    geometry=_geometry(codes,world,origin,world_origin,resolution,pose)
    if geometry is None:
        return None
    occupied=np.empty(codes.shape,dtype=np.bool_)
    result=output_kernel(*codes.shape,*world.shape,codes,world,geometry,occupied)
    if result:
        raise RuntimeError('exact contact output failed: '+str(result))
    return occupied
