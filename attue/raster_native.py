"""Optional native raster kernel. The library has no Python or NumPy ABI dependency."""
import ctypes
import math
from pathlib import Path

import numpy as np


def _array(dtype):
    return np.ctypeslib.ndpointer(dtype=dtype, flags=("C_CONTIGUOUS", "ALIGNED"))


def _load():
    try:
        lib = ctypes.CDLL(str(Path(__file__).with_name("_raster_v1.so")))
    except OSError:
        return None
    return lib


def _raster_kernel(lib):
    function = getattr(lib, "attue_raster_v3", None)
    if function is None:
        return None
    doubles, integers, flags, codes = (_array(t) for t in (np.float64, np.int32, np.bool_, np.int8))
    function.argtypes = [ctypes.c_int]*5 + [
        doubles, doubles, doubles, doubles, doubles, integers, doubles,
        flags, flags, integers, doubles, codes, codes, flags, flags,
    ]
    function.restype = ctypes.c_int
    return function


_lib = _load()
kernel = _raster_kernel(_lib)
history_kernel = getattr(_lib, "attue_project_history_v1", None)
if history_kernel is not None:
    history_kernel.argtypes = ([ctypes.c_int]*3 + [ctypes.c_size_t] + [ctypes.c_double]*3
                               + [_array(np.float64)]*2 + [_array(np.int8)]*4)
    history_kernel.restype = None

floor_kernel = getattr(_lib, "attue_conservative_floor_v1", None)
if floor_kernel is not None:
    floor_kernel.argtypes = ([ctypes.c_int]*2 + [ctypes.c_size_t] + [ctypes.c_double]*2
                             + [_array(np.int8)] + [_array(np.float64)]*2 + [_array(np.int8)])
    floor_kernel.restype = ctypes.c_int


def conservative_floor(codes, u, v, yaw):
    """Reproject a categorical floor grid, requiring full coverage to report free."""
    source = np.ascontiguousarray(codes, dtype=np.int8)
    u, v = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    if (source.ndim != 2 or not min(source.shape) or max(source.shape) > np.iinfo(np.int32).max
            or u.shape != v.shape or not math.isfinite(yaw)):
        raise ValueError("invalid floor projection geometry")
    if floor_kernel is None:
        from .history_map import _in_frame, _resample
        if not (np.isfinite(u).all() and np.isfinite(v).all()):
            raise ValueError("non-finite floor projection coordinate")
        return _resample(lambda i, j: _in_frame(source, i, j), u, v, yaw, conservative_free=True)
    output = np.empty(u.shape, dtype=np.int8)
    status = floor_kernel(*source.shape, u.size, math.cos(yaw), math.sin(yaw), source,
                          np.ascontiguousarray(u), np.ascontiguousarray(v), output)
    if status != 0:
        raise ValueError("non-finite floor projection coordinate")
    return output


def project_history(sources, u, v, cosine, sine, cancelled):
    """Reproject one or two equal-sized layers in bounded, interruptible chunks."""
    u_flat = np.ascontiguousarray(u, dtype=np.float64).ravel()
    v_flat = np.ascontiguousarray(v, dtype=np.float64).ravel()
    if u.shape != v.shape or not 1 <= len(sources) <= 2 or any(
            src.ndim != 2 or src.shape != sources[0].shape for src in sources):
        raise ValueError("inconsistent history projection buffers")
    first, last = (np.ascontiguousarray(src, dtype=np.int8) for src in (sources[0], sources[-1]))
    outputs = [np.empty(u.shape, dtype=np.int8) for _ in sources]
    out_first, out_last = outputs[0].ravel(), outputs[-1].ravel()
    radius = (1 + abs(cosine) + abs(sine))/2 - 1e-9
    chunk = 8192 if cancelled is not None else max(1, u.size)
    for start in range(0, u.size, chunk):
        if cancelled is not None and cancelled():
            return None
        part = slice(start, min(start + chunk, u.size))
        history_kernel(*first.shape, len(sources), part.stop-start, cosine, sine, radius,
                       u_flat[part], v_flat[part], first, last, out_first[part], out_last[part])
    return outputs


def raster(local, z, uv, ray_bins, boxes, person, witness, cell_bins, cell_dist, limits, *,
           collect_background=True):
    u, v = uv
    if (z.ndim != 2 or u.shape != z.shape or v.shape != z.shape or local.shape != (*z.shape, 3)
            or ray_bins.shape != z.shape or person.shape != z.shape or witness.ndim != 2 or cell_bins.shape != witness.shape
            or cell_dist.shape != witness.shape or len(limits) != 11):
        raise ValueError("inconsistent raster buffers")
    grid = np.empty(witness.shape, np.int8)
    static = np.empty_like(grid)
    dynamic = np.empty(witness.shape, bool)
    background = np.empty(z.shape, bool)
    bounds = np.array(boxes if boxes is not None else (), dtype=float).reshape(-1, 8)
    rc = kernel(*z.shape, *grid.shape, -1 if boxes is None else len(bounds),
                np.asarray(limits, dtype=float), local, z, u, v, ray_bins, bounds,
                person, witness, cell_bins, cell_dist, grid, static, dynamic, background)
    if rc != 0:
        raise RuntimeError("native depth raster rejected geometry or could not allocate workspace")
    points = local[background] if collect_background and boxes is not None else np.empty((0, 3))
    return grid, static, dynamic, points
