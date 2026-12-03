"""Frozen pre-optimization contact raster methods: exact regression oracle."""
import math
import numpy as np
from attue.evidence_retention import ContactRetention
from attue.source_sweep import patch_evidence
from attue.handoff_cells import _frozen

class ReferenceContact(ContactRetention):
    def _observe(self,codes,stamp,pose):
        self._roll(pose)
        aligned=self._aligned_slice(pose)
        if aligned is not None:
            old=self._world[aligned]
            times=self._measured_at[aligned]
            times[(codes==1)&(old==0)]=stamp
            times[codes==0]=np.nan
            old[codes>=0]=codes[codes>=0]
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
