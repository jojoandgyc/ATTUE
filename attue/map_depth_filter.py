"""Map-only quality check for short registered optical-Z returns."""
import numpy as np


POLICY = 'isolated_near_history_only_v1'
NEAR_MM = 350
MIN_PEERS = 4
PEER_DELTA_MM = 25
REPEAT_WINDOW_S = .25
MIN_REPEAT_SPAN_S = .10


def isolated_samples(depth, rows, cols):
    """Indices of near samples without four similar neighbours in a 5x5 patch.

    The caller supplies valid near samples only. Border pixels count only
    genuine in-image neighbours; missing depth never contributes support.
    """
    center=depth[rows,cols].astype(np.int32)
    peers=np.zeros(center.shape,np.uint8)
    height,width=depth.shape
    for dy in range(-2,3):
        for dx in range(-2,3):
            if not (dx or dy):
                continue
            r,c=rows+dy,cols+dx
            inside=(r>=0)&(r<height)&(c>=0)&(c<width)
            neighbour=depth[r.clip(0,height-1),c.clip(0,width-1)].astype(np.int32)
            peers+=inside&(neighbour>=150)&(np.abs(neighbour-center)<=PEER_DELTA_MM)
    return peers<MIN_PEERS