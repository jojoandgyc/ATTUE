"""Bounded fixed-world contact memory, prepared on the depth producer only.

Real new hit/clear patches update one world-axis raster. Old occupancy is never
rotated or repeatedly re-rasterized; measured wheel motion only changes the
query pose. Each cell keeps its original measured_at until observed clear.
"""
from collections import OrderedDict, deque
from dataclasses import dataclass
from functools import lru_cache
import math
import zlib

import numpy as np

from .action_execution import motion_from_feedback
from .handoff_cells import _frozen
from .live_mapping import ORIGIN
from .perception import RESOLUTION
from .source_sweep import patch_evidence
from .map_depth_filter import MIN_REPEAT_SPAN_S, REPEAT_WINDOW_S
from .spatial_frames import compose_planar as _compose
from . import contact_native


@lru_cache(maxsize=3)
def _cells(shape, origin, resolution):
    rows,cols=np.indices(shape)
    return rows.ravel(),cols.ravel(),(origin[0]+(cols+.5)*resolution).ravel(),(origin[1]+(rows+.5)*resolution).ravel()


class _HistoricalGap(ValueError):
    """Received, ordered samples cannot ever bracket this interval."""
    def __init__(self,message,resume_at):
        super().__init__(message)
        self.resume_at=resume_at


def historical_motion(history,start,end,model):
    """Integrate real, already received samples at historical exposure edges.

    A >150 ms edge is accepted only with its real before/after samples no more
    than300 ms apart. This is retrospective support, never a new feedback row
    or a relaxed controller-current feedback limit.
    """
    if not all(map(math.isfinite,(start,end))) or end<start:
        raise ValueError('invalid historical exposure clock')
    rows=tuple(history)
    if any(len(row)<4 or row[3] is not True or not all(math.isfinite(v) for v in row[:3]) for row in rows):
        raise ValueError('untrusted historical feedback')
    if any(not 0<b[0]-a[0] for a,b in zip(rows,rows[1:])):
        raise ValueError('non-monotonic historical feedback')
    def edge(stamp):
        index=next((i for i in range(len(rows)-1,-1,-1) if rows[i][0]<=stamp),None)
        if index is None:
            if rows:
                raise _HistoricalGap('missing feedback before historical exposure',rows[0][0])
            raise ValueError('missing feedback before historical exposure')
        if stamp-rows[index][0]>.15+1e-9:
            if index+1>=len(rows):
                raise ValueError('unbracketed historical exposure')
            if rows[index+1][0]-rows[index][0]>.3+1e-9:
                raise _HistoricalGap('historical feedback gap',rows[index+1][0])
        return index
    first,last=edge(start),edge(end)
    for a,b in zip(rows[first:last],rows[first+1:last+1]):
        if b[0]-a[0]>.3+1e-9:
            raise _HistoricalGap('historical feedback gap',b[0])
    pose=(0.,0.,0.)
    for index in range(first,last+1):
        lo=max(start,rows[index][0])
        hi=min(end,rows[index+1][0] if index+1<len(rows) else end)
        dt=hi-lo
        if dt<=0:
            continue
        v,w=model.motion(rows[index][1],rows[index][2])
        if not all(map(math.isfinite,(v,w))):
            raise ValueError('invalid measured historical motion')
        if abs(w)<1e-9:
            delta=(v*dt,0.,0.)
        else:
            delta=(v/w*math.sin(w*dt),v/w*(1-math.cos(w*dt)),w*dt)
        pose=_compose(pose,delta)
    return pose,model.motion(rows[last][1],rows[last][2])


@dataclass(frozen=True)
class _SourceDiagnostic:
    frame_stamp: float
    measured_at: float
    occupied: np.ndarray
    aligned_at: float


@dataclass(frozen=True)
class _Pending:
    stamp: float
    codes: bytes
    cap: int | None = None
    isolated: bytes | None = None


@dataclass(frozen=True)
class RetainedSources:
    """Sparse provenance for the near-body cells that can veto a wheel pair."""
    rows: object
    world_centers: object = None

    def at(self,row,col):
        return self.rows.get((row,col),(None,None))

    def world_at(self,row,col):
        return self.world_centers.get((row,col)) if self.world_centers is not None else None


class ContactRetention:
    """One rolling world raster; exceptional unaligned frames are compressed."""
    def __init__(self, origin=ORIGIN, resolution=RESOLUTION, max_unaligned_sources=2048):
        self.origin,self.resolution=tuple(origin),float(resolution)
        self.max_unaligned_sources=max_unaligned_sources
        self.generation=self.shape=None
        self.armed=False
        self.unlocalized_overflow=False
        # The first real exposure at which known contact alignment was lost.
        # Subsequent holes do not turn this one event into a new hazard/clock.
        self.unresolved_contact_at=None
        self._alignment_cut_at=None
        self._pending=[]
        self._pose=(0.,0.,0.)
        self._aligned_at=self._world_reference=None
        self._world=np.zeros((384,384),np.uint8)
        self._measured_at=np.full(self._world.shape,np.nan)
        self._world_origin=(-192*self.resolution,-192*self.resolution)
        self._capture_by_stamp=OrderedDict()
        self._near_frames=deque(maxlen=8)
        self._near_result=None

    @property
    def sources(self):
        """Audit-only original times, not a producer list of full source masks."""
        occupied=_frozen(self._world)
        result=[_SourceDiagnostic(self._world_reference,float(stamp),occupied,self._aligned_at)
                for stamp in np.unique(self._measured_at[self._world!=0])]
        result.extend(_SourceDiagnostic(p.stamp,p.stamp,occupied,-math.inf) for p in self._pending)
        return result

    def alignment_diagnostic(self):
        """Snapshot only; neither an obstacle clearance nor a permission."""
        if self.unlocalized_overflow:
            state="pending_overflow"
        elif self.unresolved_contact_at is None:
            state="waiting_without_contact" if self._pending else "no_unresolved_contact"
        elif self._pending:
            state="awaiting_alignment"
        elif self.unresolved_contact_at==self._alignment_cut_at:
            state="pre_reference_contact_quarantined"
        else:
            state="unresolved_contact"
        return (state,self.unresolved_contact_at,self._alignment_cut_at,
                self._world_reference,len(self._pending))

    def quarantine_reference(self):
        """Identify the new local reference independently of map coverage."""
        return self._world_reference if self._alignment_cut_at is not None else None

    def provenance(self,packet,occupied,*,trace=False):
        """Bind an occupied output cell to a genuine, overlapping world hit.

        This is diagnostic only. Ambiguous or unavailable provenance must not
        affect occupancy, and the current CAP cannot impersonate an old hit.
        """
        from types import MappingProxyType
        from .handoff_cells import _near_cells
        if self._aligned_at!=packet.depth_exposure_s or self._pending:
            return RetainedSources(MappingProxyType({}))
        grid,static,dynamic,_=packet.prepared_layers
        rows,cols,x,y=_near_cells(grid.shape,self.origin,self.resolution)
        keep=(occupied[rows,cols] & (grid[rows,cols]!=1) & (static[rows,cols]!=1)
              & ~dynamic[rows,cols])
        rows,cols,x,y=(a[keep] for a in (rows,cols,x,y))
        if not len(rows):
            return RetainedSources(MappingProxyType({}))
        res=self.resolution
        px,py,yaw=self._pose
        c,s=math.cos(yaw),math.sin(yaw)
        wx=(px+c*x-s*y-self._world_origin[0])/res
        wy=(py+s*x+c*y-self._world_origin[1])/res
        ix,iy=np.floor(wx).astype(int),np.floor(wy).astype(int)
        support=(abs(c)+abs(s))*.5
        earliest=np.full(rows.shape,np.inf)
        if trace:
            best_i,best_j=np.zeros_like(ix),np.zeros_like(iy)
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                i,j=ix+dx,iy+dy
                qx,qy=i+.5-wx,j+.5-wy
                overlap=(np.abs(qx)<.5+support-1e-10)&(np.abs(qy)<.5+support-1e-10)
                overlap&=(np.abs(c*qx+s*qy)<.5+support-1e-10)&(np.abs(-s*qx+c*qy)<.5+support-1e-10)
                valid=overlap & (i>=0)&(j>=0)&(i<self._world.shape[1])&(j<self._world.shape[0])
                indices=np.flatnonzero(valid)
                stamp=self._measured_at[j[indices],i[indices]]
                indices,stamp=indices[np.isfinite(stamp)],stamp[np.isfinite(stamp)]
                if trace:
                    better=indices[stamp<earliest[indices]]
                    best_i[better],best_j[better]=i[better],j[better]
                earliest[indices]=np.minimum(earliest[indices],stamp)
        found,centers={},{}
        for k,(r,col,stamp) in enumerate(zip(rows,cols,earliest)):
            if math.isfinite(stamp):
                stamp=float(stamp)
                key=(int(r),int(col))
                found[key]=(self._capture_by_stamp.get(stamp),stamp)
                if trace:
                    centers[key]=(float(self._world_origin[0]+(best_i[k]+.5)*res),
                                  float(self._world_origin[1]+(best_j[k]+.5)*res))
        return RetainedSources(MappingProxyType(found),MappingProxyType(centers) if trace else None)

    def trace_pose(self,stamp):
        """Snapshot of the wheel-based retention frame, never the visual pose."""
        return dict(reference_at=self._world_reference,aligned_at=self._aligned_at,
                    pending_count=len(self._pending),
                    axle_pose=self._pose if self._aligned_at==stamp and not self._pending else None,
                    isolated_history_result=self._near_result if self._aligned_at==stamp and not self._pending else None)

    def _reset(self,stamp=None):
        self._world.fill(0)
        self._measured_at.fill(np.nan)
        self._pending=[]
        self.unlocalized_overflow=False
        self.unresolved_contact_at=None
        self._alignment_cut_at=None
        self._pose=(0.,0.,0.)
        self._aligned_at=self._world_reference=stamp
        self._world_origin=(-192*self.resolution,-192*self.resolution)
        self._capture_by_stamp.clear()
        self._near_frames.clear()
        self._near_result=None

    def _observe_frame(self,codes,observation,pose):
        """Remember a sparse near hit only with consecutive aligned support."""
        stamp,cap=observation.stamp,observation.cap
        self._near_result=None
        if observation.isolated is None:
            self._near_frames.clear()
            self._observe(codes,stamp,pose,cap)
            return
        isolated=np.frombuffer(zlib.decompress(observation.isolated),bool).reshape(codes.shape)
        r,c=np.nonzero(isolated)
        x=self.origin[0]+(c+.5)*self.resolution
        y=self.origin[1]+(r+.5)*self.resolution
        continuous=np.ones(len(r),bool)
        promoted=np.zeros(len(r),bool)
        for previous,previous_pose,previous_codes in reversed(self._near_frames):
            age=stamp-previous
            if age>REPEAT_WINDOW_S or not continuous.any():
                break
            half=self.resolution/2
            hit=patch_evidence(previous_codes,self.origin,self.resolution,pose,previous_pose,x,y,half,half)==1
            continuous &= hit
            if age>=MIN_REPEAT_SPAN_S:
                promoted=continuous
                break
        filtered=codes.copy()
        filtered[r[~promoted],c[~promoted]]=-1  # no new hit and no invented clear
        self._observe(filtered,stamp,pose,cap)
        self._near_frames.append((stamp,pose,codes))
        self._near_result=dict(held_cells=int((~promoted).sum()),promoted_cells=int(promoted.sum()))

    def _roll(self,pose):
        # Keep the camera's complete finite grid in one fixed-axis map. Integer
        # translations preserve world cell boundaries and original hit times.
        rows,cols=self.shape
        points=np.array([(self.origin[0]+x*cols*self.resolution,
                          self.origin[1]+y*rows*self.resolution) for x in (0,1) for y in (0,1)])
        c,s=math.cos(pose[2]),math.sin(pose[2])
        world=points@np.array([[c,s],[-s,c]])+np.array(pose[:2])
        old=np.array(self._world_origin)
        lower=np.floor((world.min(0)-old)/self.resolution).astype(int)-1
        upper=np.ceil((world.max(0)-old)/self.resolution).astype(int)+1
        if (lower>=0).all() and (upper<np.array(self._world.shape[::-1])).all():
            return
        new=np.floor(np.array(pose[:2])/self.resolution).astype(int)-np.array(self._world.shape[::-1])//2
        delta=new-np.rint(old/self.resolution).astype(int)
        dc,dr=map(int,delta)
        if abs(dr)>=self._world.shape[0] or abs(dc)>=self._world.shape[1]:
            self._world.fill(0);self._measured_at.fill(np.nan)
        else:
            self._world=np.roll(self._world,(-dr,-dc),(0,1))
            self._measured_at=np.roll(self._measured_at,(-dr,-dc),(0,1))
            for array,fill in ((self._world,0),(self._measured_at,np.nan)):
                if dr>0:array[-dr:,:]=fill
                elif dr<0:array[:-dr,:]=fill
                if dc>0:array[:,-dc:]=fill
                elif dc<0:array[:,:-dc]=fill
        self._world_origin=tuple(new*self.resolution)

    def _aligned_slice(self,pose):
        if abs(math.remainder(pose[2],2*math.pi))>1e-12:
            return None
        offset=(np.array(pose[:2])+np.array(self.origin)-np.array(self._world_origin))/self.resolution
        integer=np.rint(offset).astype(int)
        if np.max(np.abs(offset-integer))>1e-9:
            return None
        col,row=map(int,integer)
        h,w=self.shape
        if row<0 or col<0 or row+h>self._world.shape[0] or col+w>self._world.shape[1]:
            return None
        return np.s_[row:row+h,col:col+w]

    def _observe(self,codes,stamp,pose,cap=None):
        if cap is not None:
            self._capture_by_stamp[stamp]=cap
            if len(self._capture_by_stamp)>4096:
                self._capture_by_stamp.popitem(last=False)
        self._roll(pose)
        aligned=self._aligned_slice(pose)
        if aligned is not None:
            old=self._world[aligned]
            times=self._measured_at[aligned]
            times[(codes==1)&(old==0)]=stamp
            times[codes==0]=np.nan
            old[codes>=0]=codes[codes>=0]
            return
        if contact_native.observe(codes,self._world,self._measured_at,self.origin,
                                  self._world_origin,self.resolution,pose,stamp):
            return
        rr,cc=np.nonzero(codes>=0)
        if not len(rr):
            return
        x=self.origin[0]+(cc+.5)*self.resolution
        y=self.origin[1]+(rr+.5)*self.resolution
        c,s=math.cos(pose[2]),math.sin(pose[2])
        col=np.floor((pose[0]+c*x-s*y-self._world_origin[0])/self.resolution).astype(int)
        row=np.floor((pose[1]+s*x+c*y-self._world_origin[1])/self.resolution).astype(int)
        dr=np.array([-1,-1,-1,0,0,0,1,1,1])
        dc=np.array([-1,0,1,-1,0,1,-1,0,1])
        r=row[:,None]+dr;cindex=col[:,None]+dc
        valid=(r>=0)&(cindex>=0)&(r<self._world.shape[0])&(cindex<self._world.shape[1])
        flat=np.unique((r*self._world.shape[1]+cindex)[valid])
        r,cindex=np.divmod(flat,self._world.shape[1])
        x=self._world_origin[0]+(cindex+.5)*self.resolution
        y=self._world_origin[1]+(r+.5)*self.resolution
        evidence=patch_evidence(codes,self.origin,self.resolution,(0.,0.,0.),pose,
                                x,y,self.resolution/2,self.resolution/2)
        clear=evidence==0
        self._world[r[clear],cindex[clear]]=0
        self._measured_at[r[clear],cindex[clear]]=np.nan
        hit=evidence==1
        nr,nc=r[hit],cindex[hit]
        new=self._world[nr,nc]==0
        self._measured_at[nr[new],nc[new]]=stamp
        self._world[nr,nc]=1

    def _output(self,codes,pose):
        occupied=codes==1
        aligned=self._aligned_slice(pose)
        if aligned is not None:
            occupied |= (codes==-1)&(self._world[aligned]!=0)
            return _frozen(occupied)
        native=contact_native.output(codes,self._world,self.origin,self._world_origin,
                                     self.resolution,pose)
        if native is not None:
            return _frozen(native)
        rr,cc=np.nonzero(codes==-1)
        if not len(rr) or not self._world.any():
            return _frozen(occupied)
        x=self.origin[0]+(cc+.5)*self.resolution
        y=self.origin[1]+(rr+.5)*self.resolution
        c,s=math.cos(pose[2]),math.sin(pose[2])
        col=np.floor((pose[0]+c*x-s*y-self._world_origin[0])/self.resolution).astype(int)
        row=np.floor((pose[1]+s*x+c*y-self._world_origin[1])/self.resolution).astype(int)
        padded=np.pad(self._world,2)
        h=padded[:,:-2]|padded[:,1:-1]|padded[:,2:]
        nearby=h[:-2]|h[1:-1]|h[2:]
        valid=(row>=-1)&(col>=-1)&(row<=self._world.shape[0])&(col<=self._world.shape[1])
        candidates=np.flatnonzero(valid)
        candidates=candidates[nearby[row[candidates]+1,col[candidates]+1]!=0]
        if len(candidates):
            hit=patch_evidence(self._world,self._world_origin,self.resolution,pose,(0.,0.,0.),
                x[candidates],y[candidates],self.resolution/2,self.resolution/2)==1
            indices=candidates[hit]
            occupied[rr[indices],cc[indices]]=True
        return _frozen(occupied)

    def update(self,packet,wheels=(),model=None):
        grid,static,dynamic,_=packet.prepared_layers
        measured=(grid==1)|(static==1)|dynamic
        codes=np.where(measured,1,np.where(grid==0,0,-1)).astype(np.int8)
        stamp=packet.depth_exposure_s
        if self.generation!=packet.camera_generation or self.shape!=grid.shape:
            self.generation,self.shape=packet.camera_generation,grid.shape
            self._reset()
            self.armed=False
        if not self.armed:
            try:
                if model is None:raise ValueError('no actual wheel model')
                motion_from_feedback(wheels,stamp,stamp,model)
            except (TypeError,ValueError):
                return _frozen(measured),False
            self.armed=True
            self._reset(stamp)
        waiting=bool(self._pending)
        cap=getattr(packet,'cap',None)
        isolated=getattr(packet,'history_isolated',None)
        if isolated is not None:
            isolated=zlib.compress(isolated.tobytes(),1)
        pending=self._pending+[_Pending(stamp,zlib.compress(codes.tobytes(),1),cap,isolated)]
        for index,observation in enumerate(pending):
            try:
                if observation.stamp==self._aligned_at:
                    pose=self._pose
                elif model is None:
                    raise ValueError('no actual wheel model')
                else:
                    delta,_=historical_motion(wheels,self._aligned_at,observation.stamp,model)
                    pose=_compose(self._pose,delta)
            except (TypeError,ValueError) as exc:
                self._pending=pending[index:]
                complete_clear=(codes==0).all()
                if complete_clear and not isinstance(exc,_HistoricalGap) and self._alignment_cut_at is None:
                    # Preserve the existing full-clear reset. It cannot clear a
                    # known gap from a frame inside that gap or a pending wait
                    # in a reference that is already under quarantine.
                    self._reset(stamp)
                    return _frozen(measured),False
                if len(self._pending)>self.max_unaligned_sources:
                    self.unlocalized_overflow=True
                    self._pending=self._pending[-self.max_unaligned_sources:]
                # Missing motion alignment is not itself an obstacle. This is
                # one loss event, not one new global veto for every later raw
                # frame containing the same remote wall or missing depth.
                known=bool(measured.any() or self._world.any())
                if known and (not waiting or self.unresolved_contact_at is None):
                    self.unresolved_contact_at=stamp
                if isinstance(exc,_HistoricalGap) and stamp>=exc.resume_at:
                    try:
                        motion_from_feedback(wheels,stamp,stamp,model)
                    except (TypeError,ValueError):
                        pass
                    else:
                        if complete_clear:
                            self._reset(stamp)
                            return _frozen(measured),False
                        # A true recorded gap cannot be repaired by later
                        # samples. Start a new *local* coordinate reference,
                        # quarantine the old unplaceable geometry, and retain
                        # its one-time action revocation event. This does not
                        # claim that old unknown space was measured clear.
                        event=self.unresolved_contact_at
                        self._reset(stamp)
                        self.unresolved_contact_at=self._alignment_cut_at=event
                        self._observe_frame(codes,pending[-1],self._pose)
                        return self._output(codes,self._pose),event is not None
                return _frozen(measured),self.unresolved_contact_at is not None
            original=np.frombuffer(zlib.decompress(observation.codes),np.int8).reshape(self.shape)
            self._observe_frame(original,observation,pose)
            self._pose,self._aligned_at=pose,observation.stamp
        self._pending=[]
        if not self.unlocalized_overflow:
            # A later wait that actually caught up is not a second quarantine.
            self.unresolved_contact_at=self._alignment_cut_at
        return self._output(codes,self._pose),self.unresolved_contact_at is not None
