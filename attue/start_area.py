"""Single operator-observed level starting corridor in a fixed, continuous odom epoch."""
import math
import numpy as np


class StartArea:
    def __init__(self, length, body):
        if not math.isfinite(length) or not 0<=length<=2:
            raise ValueError("start clearance must be 0..2 metres beyond the nose")
        self.length, self.body = length, body
        self.epoch = self.anchor = self.stamp = None
        self.retired = False
        self.blocked = None
        self.res = .05

    def break_epoch(self):
        if self.anchor is not None:
            self.retired = True

    def apply(self, obs, *, arm):
        """Return a planner-only overlay. Published sensor grids remain observational."""
        if self.retired or self.length==0 or obs.pose is None:
            return obs.static, 0
        epoch = (obs.camera_generation,obs.epoch)
        if self.anchor is None:
            if not arm:
                return obs.static,0
            self.epoch,self.anchor,self.stamp = epoch,obs.pose,obs.depth_exposure_s
            # Persistent invalidation in the start frame. Resolution is independent of camera pixels.
            total=self.body.front+self.body.rear+self.length
            self.blocked = np.zeros((math.ceil(1/self.res),math.ceil(total/self.res)),bool)
        if epoch!=self.epoch or obs.depth_exposure_s-self.stamp>25.:
            self.retired=True
            return obs.static,0
        x,y,theta=obs.pose
        ax,ay,heading=self.anchor
        c,s=math.cos(heading),math.sin(heading)
        dx,dy=c*(x-ax)+s*(y-ay),-s*(x-ax)+c*(y-ay)
        if dx>self.body.front+self.length or abs(dy)>1.:
            self.retired=True
            return obs.static,0
        co,si=math.cos(theta-heading),math.sin(theta-heading)
        # Project only the bounded start rectangle into this observation's grid.
        ox,oy=obs.origin
        res=obs.resolution
        # Include the existing body as operator-inspected at placement. The
        # moving-map cell straddling the starting bumper must remain continuous.
        low=-self.body.rear
        high=self.body.front+self.length
        X=np.array([low,low,high,high])-dx
        Y=np.array([-.5,.5,-.5,.5])-dy
        xx=co*X+si*Y
        yy=-si*X+co*Y
        r0=max(0,math.floor((yy.min()-oy)/res)); r1=min(obs.static.shape[0],math.ceil((yy.max()-oy)/res))
        k0=max(0,math.floor((xx.min()-ox)/res)); k1=min(obs.static.shape[1],math.ceil((xx.max()-ox)/res))
        if r1<=r0 or k1<=k0:
            return obs.static,0
        rows,cols=np.mgrid[r0:r1,k0:k1]
        lx=ox+(cols+.5)*res
        ly=oy+(rows+.5)*res
        xx=dx+co*lx-si*ly
        yy=dy+si*lx+co*ly
        half=.5*res*(abs(co)+abs(si))
        covered=(xx-half>=low-1e-8)&(xx+half<=high+1e-8)&(abs(yy)+half<=.5+1e-8)
        # Record the conservative world-cell rectangle of every contact (including
        # dynamic people). Unobserved on a later frame cannot resurrect that space.
        def indices(x,y):
            col=np.floor((x-low)/self.res).astype(int).clip(0,self.blocked.shape[1]-1)
            row=np.floor((y+.5)/self.res).astype(int).clip(0,self.blocked.shape[0]-1)
            return row,col
        contact=(obs.grid[rows,cols]==1)|(obs.static[rows,cols]==1)|obs.dynamic[rows,cols]
        hits=contact&(xx+half>=low)&(xx-half<=high)&(abs(yy)<=.5+half)
        rlo,clo=indices(xx-half+1e-8,yy-half+1e-8)
        rhi,chi=indices(xx+half-1e-8,yy+half-1e-8)
        for i,j in zip(*np.nonzero(hits)):
            self.blocked[rlo[i,j]:rhi[i,j]+1,clo[i,j]:chi[i,j]+1]=True
        # Integral image tests full cell intersections, including rotated cells.
        sat=np.pad(self.blocked.cumsum(0).cumsum(1),((1,0),(1,0)))
        veto=sat[rhi+1,chi+1]-sat[rlo,chi+1]-sat[rhi+1,clo]+sat[rlo,clo]>0
        promote=covered&~veto&~contact&(obs.static[rows,cols]==-1)
        if not promote.any():
            return obs.static,0
        result=obs.static.copy()
        result[rows[promote],cols[promote]]=0
        return result,int(promote.sum())

