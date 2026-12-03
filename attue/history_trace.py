"""Trace one non-free history grid cell backwards through both rasterisations."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from attue import perception as pc
from attue.history_map import HistoryMap
from attue.history_replay import PoseLookup, json_file, planar_metadata, recorded_inputs


def tf(points, pose, inverse=False):
    x,y,a = pose
    c,s=math.cos(a),math.sin(a)
    rot=np.array([[c,-s],[s,c]])
    return (points-[x,y])@rot if inverse else points@rot.T+[x,y]


def box(x0,x1,y0,y1):
    return np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],np.float64)


def cell(r,c,origin,res):
    x,y=origin[0]+c*res,origin[1]+r*res
    return box(x,x+res,y,y+res)


def area_intersection(a,b):
    # Recenter for float32 OpenCV on metre-scale polygons; ignore only numerical slivers.
    o=np.mean(b,axis=0)
    val,_=cv2.intersectConvexConvex((a-o).astype("f4"),(b-o).astype("f4"),handleNested=True)
    return max(0.,float(val))


def hits(polygon, origin, res):
    lower=np.floor((polygon.min(axis=0)-origin)/res).astype(int)
    upper=np.floor((polygon.max(axis=0)-origin)/res).astype(int)
    for j in range(lower[1],upper[1]+1):
        for i in range(lower[0],upper[0]+1):
            overlap=area_intersection(polygon,cell(j,i,origin,res))
            if overlap>1e-9:
                yield j,i,overlap


def sampled_obstacles(run, state, cache):
    cap,_,_,_,_,grid=state
    folder,records,mounts,events,epoch,clocks=cache
    key=(epoch,clocks[cap].pair_host)
    item=records[key][0]
    depth=pc._read_depth(folder,item)
    b=item["camera_binding"]; mount=mounts[(epoch,b["device"]["serial"])]
    geom=pc.camera_geometry(b,depth.shape)
    boxes=pc.person_boxes_for(events["targets"].get(key))
    if not np.array_equal(pc.make_grid(depth,geom,mount,boxes),grid):
        raise ValueError(f"failed to reproduce raw occupancy for CAP{cap}")
    step,u,v,rays=pc._sample_rays(geom)
    d=depth[::step,::step]*.001
    points=pc.to_base(rays*d[...,None],mount)
    xx,yy,zz=np.moveaxis(points,-1,0)
    ri=np.floor((yy-pc.Y_MIN)/pc.RESOLUTION).astype(int)
    ci=np.floor((xx-pc.X_MIN)/pc.RESOLUTION).astype(int)
    valid=((d>=pc._MIN_DEPTH_MM*.001)&(d<=pc._MAX_DEPTH_MM*.001)&(ri>=0)&(ci>=0)
           &(ri<grid.shape[0])&(ci<grid.shape[1])&(zz>float(mount.get("max_ground_height_m",.035))))
    obj=valid&(zz<=pc._BODY_TOP_M)
    any_box=np.zeros(d.shape,bool)
    for bounds in boxes:
        x0,y0,x1,y1=np.asarray(bounds)*[geom.width,geom.height,geom.width,geom.height]
        any_box |= (u>=x0)&(u<x1)&(v>=y0)&(v<y1)
        torso=valid&(u>=x0+.35*(x1-x0))&(u<x0+.65*(x1-x0))&(v>=y0+.30*(y1-y0))&(v<y0+.55*(y1-y0))
        if torso.any():
            obj |= torso&(np.abs(d-np.median(d[torso]))<=.15)
    grid_v,grid_u=np.nonzero(obj)
    registered_pixels=np.column_stack((grid_u*step,grid_v*step))
    return (ri[obj],ci[obj],points[obj],np.column_stack((u[obj]/geom.width,v[obj]/geom.height)),
            any_box[obj],len(boxes),registered_pixels,depth)


def trace(run,results,traj,cap,rc,ttl):
    meta,anchors,rot,_=planar_metadata(run,traj)
    clocks,wheels,gyro=recorded_inputs(run,meta,rot)
    lookup=PoseLookup(anchors,wheels,gyro)
    with np.load(results/"perception/snapshots.npz",allow_pickle=False) as z:
        origin=np.array([float(z["x_min"]),float(z["y_min"])])
        res=float(z["resolution"])
        samples=[]
        for i in np.argsort(z["sampled_at"]):
            cid,t,gen=int(z["capture_id"][i]),float(z["sampled_at"][i]),int(z["camera_generation"][i])
            if gen!=meta["camera_generation"] or not meta["first_cap"]<=cid<=cap or cid not in clocks:
                continue
            pair=clocks[cid]
            state=lookup.at_depth(pair,t,cid,"propagate")
            if state is not None:
                epoch,pose,source=state
                samples.append((cid,pair.depth_host,epoch,pose,source,z["grid"][i].copy()))
    focus=next(s for s in samples if s[0]==cap)
    _,now,epoch,pose,_,raw=focus
    r,c=rc
    if not (0<=r<raw.shape[0] and 0<=c<raw.shape[1]):
        raise ValueError("cell outside source grid")
    memory=HistoryMap(res,ttl,18.)
    for _,t,e,p,_,g in samples:
        memory.update(t,p,g,origin,e)
    actual=int(memory.view(now,pose,raw.shape,origin)[r,c])
    recent=[s for s in samples if s[2]==epoch and 0<=now-s[1]<=ttl]
    f=cell(r,c,origin,res); world=tf(f,pose)
    fm=json_file(results/"local/summary.json")["footprint_m"]
    body=box(-fm["rear"],fm["front"],-fm["width"]/2,fm["width"]/2)
    strip=box(fm["front"],fm["front"]+.01,-fm["width"]/2,fm["width"]/2)
    steps=[]
    source_caps={}
    recent_hits={}
    world_zero=np.array([0.,0.])
    review_caps={1785,1800,cap}
    for wr,wc,read_area in hits(world,world_zero,res):
        tile=cell(wr,wc,world_zero,res)
        value=-1; last=None; cells=[]
        changes=[]; reviews=[]
        for cid,t,_,p,_,g in recent:
            tiles=list(hits(tf(tile,p,True),origin,res))
            codes=[int(g[j,i]) if 0<=j<g.shape[0] and 0<=i<g.shape[1] else -1 for j,i,_ in tiles]
            occ=[[int(j),int(i)] for (j,i,_),v in zip(tiles,codes) if v==1]
            if cid in review_caps:
                reviews.append(dict(cap=cid,support_area_pct={str(code):
                    round(100*sum(tile[2] for tile,v in zip(tiles,codes) if v==code)/(res*res),3)
                    for code in (-1,0,1)},raw_cell_codes={f"{j},{i}":v for (j,i,_),v in zip(tiles,codes)}))
            if occ or (codes and all(v==0 for v in codes)):
                value=1 if occ else 0; last=cid; cells=occ
                changes.append({"cap":cid,"value":value,"occupied_cells":occ})
                if occ:
                    recent_hits.setdefault(cid,set()).update(map(tuple,occ))
        ix,iy=wc%memory.side,wr%memory.side
        actual_world=(int(memory._codes[iy,ix]) if memory._times[iy,ix]>=now-ttl else -1)
        if value!=actual_world:
            raise ValueError(f"reverse replay differs from actual ring at {(wr,wc)}: {value} vs {actual_world}")
        steps.append(dict(world_rc=[int(wr),int(wc)],query_overlap_m2=read_area,last_measured_cap=last,
                          final_world_value=value,source_rc=cells,history=changes,requested_frame_evidence=reviews))
        if value==1:
            source_caps.setdefault(last,set()).update(map(tuple,cells))
    direct_value=int(raw[r,c])
    if direct_value!=-1:
        reverse=direct_value
    elif any(s["final_world_value"]==1 for s in steps):
        reverse=1
    else:
        reverse=0 if steps and all(s["final_world_value"]==0 for s in steps) else -1
    if reverse!=actual:
        raise ValueError("query reprojection mismatch")
    folder,records,mounts,_=pc._read_depth_index(run)
    cache=(folder,records,mounts,pc.archive_events(run),meta["camera_generation"],clocks)
    bounds=[f[0,0],f[1,0],f[0,1],f[2,1]]
    details=[]; drawings=[]
    def point_inside(p,rect):
        return ((p[:,0]>=rect[0,0])&(p[:,0]<rect[1,0])&(p[:,1]>=rect[0,1])&(p[:,1]<rect[2,1]))
    for cid,src_rc in sorted(recent_hits.items()):
        ss=next(s for s in recent if s[0]==cid)
        j,i,xyz,uv,membership,nboxes,registered,depth=sampled_obstacles(run,ss,cache)
        polyset=[]; endpoints=[]; pixels=[]; dpx=[]; cells=[]
        for sj,si in sorted(src_rc):
            original=tf(tf(cell(sj,si,origin,res),ss[3]),pose,True)
            polyset.append(original)
            selected=(j==sj)&(i==si)
            if not selected.any():
                raise ValueError("no measured endpoints for source occupancy")
            points=tf(tf(xyz[selected,:2],ss[3]),pose,True)
            endpoints.extend(points.tolist());pixels.extend(uv[selected].tolist())
            dpx.extend(registered[selected].tolist())
            cells.append(dict(source_rc=[sj,si],retained_contributor=(sj,si) in source_caps.get(cid,set()),
                              source_polygon_current_base_m=original.tolist(),
                              projected_cell_overlap_query_m2=area_intersection(original,f),
                              projected_cell_overlap_body_m2=area_intersection(original,body),
                              measured_endpoints=len(points),endpoints_in_cell=int(point_inside(points,f).sum()),
                              endpoints_in_current_body=int(point_inside(points,body).sum()),
                              endpoints_in_first_cm_strip=int(point_inside(points,strip).sum()),
                              source_height_min_max_m=[float(xyz[selected,2].min()),float(xyz[selected,2].max())],
                              endpoints_in_detector_box=int(membership[selected].sum())))
        points=np.asarray(endpoints); center=points.mean(axis=0)
        detail=dict(cap=cid,age_s=now-ss[1],source_pose=ss[4],retained=cid in source_caps,
                    source_bound_boxes=nboxes, source_cells=cells,projected_endpoints_current_base_m=points.tolist(),
                    projected_endpoint_mean_xy_m=center.tolist(),normalized_source_rgb_uv=pixels,
                    registered_depth_pixels_uv=dpx)
        details.append(detail); drawings.append((cid,polyset,points,depth,np.array(dpx)))
    return dict(focus_cap=cap,window_s=ttl,query_rc=[r,c],raster_resolution_m=res,
                raw_current_value=direct_value,reconstructed_history_value=actual,footprint_m=fm,
                exposure_time_basis="per-CAP registered depth_device_us paired with color_device_us",
                query_current_xy_bounds_m=bounds,query_world_polygon_m=world.tolist(),
                query_world_center_m=np.mean(world,axis=0).tolist(),query_current_pose_world_xyyaw=list(pose),
                query_area_inside_current_body_pct=min(100.,100*area_intersection(f,body)/(res*res)),
                query_area_inside_first_cm_strip_pct=100*area_intersection(f,strip)/(res*res),
                world_contributors=steps,raw_source_details=details,pose_assumption="planar old measurements transformed via recorded OpenVINS and, as needed, short wheel/gyro propagation; no current truth or semantic segmentation"),drawings,meta["camera_generation"]


def plot(run,result, drawings, generation, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    fig,axes=plt.subplots(1,1+len(drawings),figsize=(4.1*(1+len(drawings)),4),squeeze=False,constrained_layout=True)
    ax=axes[0,0]
    xmin,xmax,ymin,ymax=result["query_current_xy_bounds_m"]
    def paint(poly,color,ls,alpha=1):
        ax.add_patch(Polygon(np.column_stack((-poly[:,1],poly[:,0])),closed=True,ec=color,fc="none",ls=ls,lw=1.5,alpha=alpha))
    dims=result["footprint_m"]
    paint(box(-dims["rear"],dims["front"],-dims["width"]/2,dims["width"]/2),"#34485e","-")
    paint(box(xmin,xmax,ymin,ymax),"#cb3427","-")
    colors=("#078275","#7b46a6","#94662d")
    for k,(cid,polys,points,depth,uv) in enumerate(drawings):
        color=colors[k%len(colors)]
        for p in polys:
            paint(p,color,"--",.7)
        ax.scatter(-points[:,1],points[:,0],s=6,color=color,label=f"CAP{cid}",alpha=.72)
        imax=axes[0,k+1]
        img=np.ma.masked_equal(depth,0).astype(float)*.001
        pic=imax.imshow(img,cmap="cividis",vmin=.2,vmax=4.5)
        imax.scatter(uv[:,0],uv[:,1],s=55,facecolor="none",edgecolors="#ff4735",lw=1.5)
        imax.set_title(f"CAP{cid} | registered depth & source pixel")
        fig.colorbar(pic,ax=imax,shrink=.65,label="depth (m)")
        imax.axis("off")
    ax.set_aspect("equal");ax.set_xlim(-ymax-.16,-ymin+.16);ax.set_ylim(xmin-.15,xmax+.15)
    ax.set_title(f"CAP{result['focus_cap']} | traced cell (red)")
    ax.set(xlabel="left   <   lateral (m)   >   right",ylabel="forward (m)")
    if drawings: ax.legend(fontsize=8)
    fig.suptitle("Registered source endpoints and source cells | wheel axle frame; offline estimate",fontsize=12)
    fig.savefig(output,dpi=155);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("run",type=Path);p.add_argument("results",type=Path);p.add_argument("trajectory",type=Path)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--cap",type=int,default=1851)
    p.add_argument("--cell",type=int,nargs=2,default=[83,30]);p.add_argument("--ttl",type=float,default=5.)
    a=p.parse_args();result,drawings,generation=trace(a.run,a.results,a.trajectory,a.cap,a.cell,a.ttl)
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/"trace.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    plot(a.run,result,drawings,generation,a.output/"trace.png")
    for k in ("raw_current_value","reconstructed_history_value","query_area_inside_current_body_pct","query_world_center_m"):
        print(k,result[k])
    for s in result["raw_source_details"]:
        c=s["source_cells"]; print(s["cap"],"retained",s["retained"],"cells",len(c),"boxes",s["source_bound_boxes"],
            {k:sum(i[k] for i in c) for k in ("projected_cell_overlap_query_m2","measured_endpoints","endpoints_in_cell",
            "endpoints_in_current_body","endpoints_in_first_cm_strip","endpoints_in_detector_box")})


if __name__=="__main__":
    main()
