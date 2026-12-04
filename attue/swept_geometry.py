"""Shared axle-frame chassis envelope and collision diagnostics; no I/O."""
import math

import numpy as np

from .planner import Footprint, Pose, Segment


MEASURED_BODY = Footprint(front=1.12, rear=.15, width=.62)
BRAKE_REACTION_S = .11


def braking_horizon(peak_rpm,deceleration_rpm_s):
    """Equivalent full-speed duration for reaction followed by linear braking."""
    return BRAKE_REACTION_S+peak_rpm/(2*deceleration_rpm_s)


def _corners(p,body):
    c,s=math.cos(p.yaw),math.sin(p.yaw)
    return [(p.x+x*c-y*s,p.y+x*s+y*c) for x in (-body.rear,body.front)
            for y in (-body.width/2,body.width/2)]


def _convex_hull(vertices):
    points=sorted(set(vertices))
    def half(seq):
        result=[]
        for p in seq:
            while len(result)>1:
                a,b=result[-2:]
                if (b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0])>1e-13:
                    break
                result.pop()
            result.append(p)
        return result
    return np.asarray(half(points)[:-1]+half(reversed(points))[:-1])


def _intersects(hull,pad,x0,x1,y0,y1,closed):
    """Test patch interiors or closed boundaries against a swept polygon."""
    eps=-1e-10 if closed else 1e-10
    x,y=(x0+x1)/2,(y0+y1)/2
    hx,hy=(x1-x0)/2,(y1-y0)/2
    lower=hull.min(axis=0)-pad; upper=hull.max(axis=0)+pad
    keep=((hx>0)&(hy>0)&(x1>lower[0]+eps)&(x0<upper[0]-eps)
          &(y1>lower[1]+eps)&(y0<upper[1]-eps))
    if not keep.any():
        return keep
    for a,b in zip(hull,np.roll(hull,-1,axis=0)):
        nx,ny=b[1]-a[1],a[0]-b[0]
        keep&=(nx*(x-a[0])+ny*(y-a[1]) <
               abs(nx)*hx+abs(ny)*hy+(pad-eps)*math.hypot(nx,ny))
    return keep


def outside_start(hull,pad,x0,x1,y0,y1,body,*,closed=False):
    """Intersect only the four strips outside the exposure-time chassis.

    Clip geometry, not occupancy codes: a partly covered cell is still
    unknown on its outer portion. Positive obstacle checks use the full cell.
    """
    front,rear,side=body.front,body.rear,body.width/2
    strips=((x0,np.minimum(x1,-rear),y0,y1),(np.maximum(x0,front),x1,y0,y1),
            (np.maximum(x0,-rear),np.minimum(x1,front),y0,np.minimum(y1,-side)),
            (np.maximum(x0,-rear),np.minimum(x1,front),np.maximum(y0,side),y1))
    hit=np.zeros_like(x0,dtype=bool)
    for strip in strips:
        hit|=_intersects(hull,pad,*strip,closed)
    return hit


def _arc_vertices(start,segment,steps,body,clearance):
    corners=_corners(start,body)
    pad=clearance
    if abs(segment.angle)>1e-12:
        radius=abs(segment.distance/segment.angle)+body.radius
        # Stable sagitta, including very shallow curves.
        pad+=2*radius*math.sin(segment.angle/(4*steps))**2
    for i in range(1,steps+1):
        end=segment.advance(start,i/steps)
        after=_corners(end,body)
        yield end,corners+after,pad
        corners=after


def arc_hulls(start,segment,steps,body,*,clearance=0.):
    """Cover the continuous chassis sweep, not only its sampled poses."""
    for end,vertices,pad in _arc_vertices(start,segment,steps,body,clearance):
        yield end,_convex_hull(vertices),pad


def sweep_steps(distance, angle):
    return max(1, math.ceil(abs(angle)/.09), math.ceil(abs(distance)/.055))


def sweep_world_bounds(sweeps, clearance):
    """World AABB enclosing the continuous chassis and wheel-stop sweeps."""
    if not sweeps:
        return None
    xmin = ymin = math.inf
    xmax = ymax = -math.inf
    for start, arc in sweeps:
        # For each chassis corner, an arc of at most pi radians lies in
        # its chord's bounding box enlarged by its maximum sagitta.
        steps = sweep_steps(arc.distance, arc.angle)
        pad = clearance + 1.e-8
        if arc.angle:
            pad += 2.*(abs(arc.distance/arc.angle)+MEASURED_BODY.radius)*math.sin(arc.angle/(4.*steps))**2
        if abs(arc.angle) > math.pi:
            pad += abs(arc.distance) + 2.*MEASURED_BODY.radius
        elif arc.angle:
            pad += 2.*(abs(arc.distance/arc.angle)+MEASURED_BODY.radius)*math.sin(arc.angle/4.)**2
        for at in (start, arc.advance(start)):
            c, sn = math.cos(at.yaw), math.sin(at.yaw)
            for dx in (-MEASURED_BODY.rear, MEASURED_BODY.front):
                for dy in (-MEASURED_BODY.width/2., MEASURED_BODY.width/2.):
                    x, y = at.x + c*dx - sn*dy, at.y + sn*dx + c*dy
                    xmin, ymin = min(xmin, x-pad), min(ymin, y-pad)
                    xmax, ymax = max(xmax, x+pad), max(ymax, y+pad)
    return xmin, ymin, xmax, ymax


def first_contact(cell_patch,shape,origin,resolution,pose,v,w,seconds,*,clearance=0.,
                  newly_swept=False, inspect_visible_portion=False, newly_swept_start_body=None):
    """Return (row, column, step, steps, pad), or an out-of-bounds reason.

    For coverage checks, newly_swept_start_body is the footprint to exclude
    at the exposure-time axle origin. Collision checks use the full sweep.
    """
    if (not all(map(math.isfinite,(*pose,v,w,seconds,clearance,resolution)))
            or min(seconds,clearance)<0 or resolution<=0):
        return 'invalid_execution_geometry'
    ox,oy=origin
    res=resolution
    steps=sweep_steps(v*seconds,w*seconds)
    start_body = MEASURED_BODY if newly_swept_start_body is None else newly_swept_start_body
    outside = False
    start, arc = Pose(*pose), Segment(v*seconds, w*seconds)
    if steps >= 4:
        # One empty, entirely in-bounds patch proves every substep empty.
        # For a boundary or a possible hit, preserve the first exact witness.
        xmin, ymin, xmax, ymax = sweep_world_bounds(((start, arc),), clearance)
        c0, c1 = math.floor((xmin-ox)/res-1e-9), math.floor((xmax-ox)/res+1e-9)+1
        r0, r1 = math.floor((ymin-oy)/res-1e-9), math.floor((ymax-oy)/res+1e-9)+1
        if 0 <= c0 < c1 <= shape[1] and 0 <= r0 < r1 <= shape[0] and (c1-c0)*(r1-r0) <= 16384:
            candidates = cell_patch(r0, r1, c0, c1)
            if candidates is None or not np.any(candidates):
                return None
    vertices_by_step = _arc_vertices(start, arc, steps, MEASURED_BODY, clearance)
    for step,(_,vertices,pad) in enumerate(vertices_by_step,1):
        # The extrema of the eight corners and of their convex hull coincide.
        # Only construct the hull if this raster patch actually contains evidence.
        xs,ys=zip(*vertices)
        lo_c=math.floor((min(xs)-pad-ox)/res-1e-9)
        hi_c=math.floor((max(xs)+pad-ox)/res+1e-9)
        lo_r=math.floor((min(ys)-pad-oy)/res-1e-9)
        hi_r=math.floor((max(ys)+pad-oy)/res+1e-9)
        if min(lo_c,lo_r)<0 or hi_c>=shape[1] or hi_r>=shape[0]:
            if not inspect_visible_portion:
                return 'outside_map'
            outside = True
            lo_c, hi_c = max(0,lo_c), min(hi_c,shape[1]-1)
            lo_r, hi_r = max(0,lo_r), min(hi_r,shape[0]-1)
            if hi_c<lo_c or hi_r<lo_r:
                continue
        mask=cell_patch(lo_r,hi_r+1,lo_c,hi_c+1)
        if mask is None:
            continue
        rows,cols=np.nonzero(mask)
        if len(rows):
            hull=_convex_hull(vertices)
            x,y=ox+(lo_c+cols)*res,oy+(lo_r+rows)*res
            if newly_swept:
                # Unknown is a coverage question: mere contact with the
                # boundary does not enter it. Measured obstacles below retain
                # their conservative closed-cell intersection test.
                intersects=outside_start(hull,pad,x,x+res,y,y+res,start_body)
            else:
                intersects=_intersects(hull,pad,x,x+res,y,y+res,True)
            hits=np.flatnonzero(intersects)
            if len(hits):
                i=hits[0]
                return lo_r+int(rows[i]),lo_c+int(cols[i]),step,steps,pad
    return 'outside_map' if outside else None


class SweepVeto(str):
    """Keep public reason codes compatible, with a separate geometric witness."""
    def __new__(cls,reason,*,witness):
        instance=super().__new__(cls,reason)
        instance.witness=witness
        return instance

    def __getnewargs_ex__(self):
        return (str(self),),{'witness':self.witness}


def result_for_hit(hit,origin,resolution,pose,v,w,seconds,*,reason='measured_contact',
                   layer=None,grid_role=None,sweep=None,camera_generation=None,
                   view_cap=None,view_exposure=None,source_cap=None,source_exposure=None,
                   clearance=0.,layers=None,retained_world_patch=None):
    if hit is None or isinstance(hit,str):
        return hit
    row,col,step,steps,pad=hit
    x=origin[0]+(col+.5)*resolution
    y=origin[1]+(row+.5)*resolution
    dx,dy=x-pose[0],y-pose[1]
    c,s=math.cos(pose[2]),math.sin(pose[2])
    witness=dict(layer=layer,grid_role=grid_role,sweep=sweep,reason=reason,
        camera_generation=camera_generation,view_cap=view_cap,view_exposure=view_exposure,
        source_cap=source_cap,source_exposure=source_exposure,cell=[row,col],
        cell_center_at_exposure_m=[x,y],cell_center_at_sweep_start_m=[c*dx+s*dy,-s*dx+c*dy],
        axle_pose_at_sweep_start=list(pose),origin=list(origin),resolution_m=resolution,
        linear_mps=v,angular_radps=w,horizon_s=seconds,step=step,steps=steps,
        clearance_m=clearance,pad_m=pad)
    if retained_world_patch is not None:
        witness['retained_world_patch']=retained_world_patch
    if layers:
        shape=next(a.shape for a in layers.values() if a is not None)
        r0,r1=max(0,row-3),min(shape[0],row+4)
        c0,c1=max(0,col-3),min(shape[1],col+4)
        # Copy at most 49 cells per layer; the asynchronous event logger writes
        # this evidence, independent of the rate-limited RGB-D scene archive.
        witness['patch']=dict(offset=[r0,c0],grid_shape=list(shape),layers={
            name:a[r0:r1,c0:c1].tolist() for name,a in layers.items() if a is not None})
    return SweepVeto(reason,witness=witness)
