"""Opt-in contact diagnostics. Projection and serialization are off the control path."""
from base64 import b64decode, b64encode
from queue import Empty, Full, Queue
import threading
import zlib

import numpy as np

from . import perception as pc
from .live_mapping import _boxes, _box_windows, _raster_geometry
from .swept_geometry import MEASURED_BODY


POLICY = 'bounded_contact_provenance_v1'
MAX_HIT_CELLS = 32


def decode_codes(encoded, shape):
    return np.frombuffer(zlib.decompress(b64decode(encoded)),dtype=np.int8).reshape(shape)


def _sample_hits(packet,mount,geom,values,rows,cols):
    """Reconstruct sample-level support for an already produced current grid.

    Only report samples over cells the live raster actually marked occupied.
    A missing reconstructed point is reported, not promoted to a measured hit.
    """
    depth=packet.depth_mm
    geometry=_raster_geometry(geom,values)
    stride,u,v,rays=geometry[:4]
    pixel_bounds=geometry[-2]
    z=depth[::stride,::stride].astype(np.float64,order='C')*.001
    xyz=pc.to_base(rays*z[...,None],mount)
    x,y,height=np.moveaxis(xyz,-1,0)
    ri=np.floor((y-pc.Y_MIN)/pc.RESOLUTION).astype(np.int32)
    ci=np.floor((x-pc.X_MIN)/pc.RESOLUTION).astype(np.int32)
    in_grid=(z>=pc._MIN_DEPTH_MM*.001)&(z<=pc._MAX_DEPTH_MM*.001)&(
        ri>=0)&(ci>=0)&(ri<pc.GRID_SHAPE[0])&(ci<pc.GRID_SHAPE[1])
    floor_top=float(mount.get('max_ground_height_m',.035))
    above=in_grid&(height>floor_top)
    body=above&(height<=pc._BODY_TOP_M)
    torso=np.zeros(z.shape,bool)
    in_box=np.zeros(z.shape,bool)
    for _,(l,t,r,b),w in _box_windows(_boxes(packet.person_boxes),geom,pixel_bounds):
        wu,wv,wz=u[w],v[w],z[w]
        in_box[w] |= (wu>=l)&(wu<=r)&(wv>=t)&(wv<=b)
        middle=above[w]&(wu>=l+.35*(r-l))&(wu<l+.65*(r-l))&(wv>=t+.30*(b-t))&(wv<t+.55*(b-t))
        if middle.any():
            torso[w] |= middle & (np.abs(wz-np.median(wz[middle]))<=.15)
    sy,sx=np.nonzero(body|torso)
    keys=ri[sy,sx]*pc.GRID_SHAPE[1]+ci[sy,sx]
    _,static,dynamic,_=packet.prepared_layers
    cells=[]
    for row,col in zip(rows,cols):
        indices=np.flatnonzero(keys==row*pc.GRID_SHAPE[1]+col)
        samples=[]
        if len(indices):
            depths=z[sy[indices],sx[indices]]
            for k in dict.fromkeys((indices[depths.argmin()],indices[depths.argmax()])):
                yy,xx=sy[k],sx[k]
                py,px=int(yy*stride),int(xx*stride)
                y0,x0=max(0,py-2),max(0,px-2)
                samples.append(dict(registered_uv=[px,py],raw_rgb_uv=[round(float(u[yy,xx]),3),round(float(v[yy,xx]),3)],
                    depth_mm=int(depth[py,px]),axle_xyz_m=xyz[yy,xx].tolist(),
                    rule='body_height' if body[yy,xx] else 'torso_extension',in_rgb_box=bool(in_box[yy,xx]),
                    depth_patch_origin_uv=[x0,y0],depth_patch_mm=depth[y0:py+3,x0:px+3].tolist()))
        cells.append(dict(cell=[int(row),int(col)],static=int(static[row,col]),person=bool(dynamic[row,col]),
                          supporting_samples=len(indices),samples=samples))
    return cells


def describe_frame(packet,mount,retention):
    """Snapshot original depth-layer evidence, not the navigation map overlay."""
    grid,static,dynamic,_=packet.prepared_layers
    codes=np.where((grid==1)|(static==1)|dynamic,1,np.where(grid==0,0,-1)).astype(np.int8)
    rows,cols=np.nonzero(codes==1)
    x=pc.X_MIN+(cols+.5)*pc.RESOLUTION
    y=pc.Y_MIN+(rows+.5)*pc.RESOLUTION
    # Prefer points near the chassis and braking envelope. The full compact
    # raster remains available even when individual pixel witnesses are capped.
    body=MEASURED_BODY
    distance=np.hypot(np.maximum(np.maximum(-body.rear-x,x-body.front),0.),
                      np.maximum(np.abs(y)-body.width/2,0.))
    order=np.argsort(distance,kind='stable')
    near=order[distance[order]<=.45+pc.RESOLUTION]
    selected=near[:MAX_HIT_CELLS]
    geom=pc.camera_geometry(packet.binding,packet.depth_mm.shape)
    values=pc._mount_parameters(mount)
    samples=_sample_hits(packet,mount,geom,values,rows[selected],cols[selected]) if len(selected) else []
    floor_height=float(mount.get('max_ground_height_m',.035))
    heights=pc.floor_witness_heights(mount,floor_height)
    low_witness_in_image=pc.floor_witness_mask(geom,values,heights)
    isolated=getattr(packet,'history_isolated',None)
    if isolated is not None:
        for cell in samples:
            cell['isolated_history_candidate']=bool(isolated[tuple(cell['cell'])])
    return dict(cap=int(packet.cap),camera_generation=int(packet.camera_generation),
        depth_exposure=packet.depth_exposure_s,color_exposure=packet.color_exposure_s,
        grid_started=packet.grid_started_s,grid_finished=packet.grid_finished_s,
        retention=retention,person_boxes=_boxes(packet.person_boxes),
        origin=[pc.X_MIN,pc.Y_MIN],resolution_m=pc.RESOLUTION,shape=list(grid.shape),
        evidence_zlib_b64=b64encode(zlib.compress(codes.tobytes(),1)).decode('ascii'),
        floor_witness_heights_m=heights,
        low_witness_fov_zlib_b64=b64encode(zlib.compress(low_witness_in_image.tobytes(),1)).decode('ascii'),
        near_hit_cells=len(near),hit_cells_omitted=len(near)-len(selected),hit_cells=samples)


class ContactTrace:
    """Best effort, bounded queue: slow diagnostics can lose frames, never delay I/O."""
    def __init__(self,log,mount,*,capacity=8):
        self.log,self.mount=log,mount
        self.queue=Queue(maxsize=capacity)
        self.closed=threading.Event()
        self.submitted=self.dropped=self.written=self.errors=0
        self.thread=None

    def start(self):
        self.thread=threading.Thread(target=self._run,name='attue-contact-trace',daemon=True)
        self.thread.start()

    def submit(self,packet,retention):
        try:
            self.queue.put_nowait((packet,retention))
            self.submitted+=1
        except Full:
            self.dropped+=1

    def _run(self):
        while not self.closed.is_set() or not self.queue.empty():
            try:
                packet,retention=self.queue.get(timeout=.1)
            except Empty:
                continue
            try:
                self.log.emit('attue_contact_trace_frame',**describe_frame(packet,self.mount,retention))
                self.written+=1
            except Exception as exc:
                self.errors+=1
                if self.errors==1:
                    self.log.emit('attue_contact_trace_error',cap=packet.cap,
                                  error=f'{type(exc).__name__}: {exc}'[:300])

    def close(self):
        self.closed.set()
        if self.thread is not None:
            self.thread.join(1.)
        self.log.emit('attue_contact_trace_summary',submitted=self.submitted,dropped=self.dropped,
                      written=self.written,errors=self.errors,
                      unfinished=self.thread is not None and self.thread.is_alive())