"""Optional native raster kernel. The library has no Python or NumPy ABI dependency."""
import ctypes
from pathlib import Path

import numpy as np


def _load():
    try:
        lib = ctypes.CDLL(str(Path(__file__).with_name("_raster_v1.so")))
        function = lib.attue_raster_v3
    except (AttributeError, OSError):
        return None
    def array(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, flags=("C_CONTIGUOUS", "ALIGNED"))
    doubles, integers, flags, codes = (array(t) for t in (np.float64, np.int32, np.bool_, np.int8))
    function.argtypes = [ctypes.c_int]*5 + [
        doubles, doubles, doubles, doubles, doubles, integers, doubles,
        flags, flags, integers, doubles, codes, codes, flags, flags,
    ]
    function.restype = ctypes.c_int
    return function


kernel = _load()


def raster(local, z, uv, ray_bins, boxes, person, witness, cell_bins, cell_dist, limits):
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
    return grid, static, dynamic, local[background]
