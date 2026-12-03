"""Trace every old occupied cell inside the user's approximate CAP1851 blue outline."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from attue import perception as pc
from attue.field_view import image_at
from attue.history_map import HistoryMap
from attue.history_replay import PoseLookup, json_file, planar_metadata, recorded_inputs
from attue.history_trace import area_intersection, cell, hits, sampled_obstacles, tf


OUTLINE_PX = [(129,349),(126,308),(134,278),(149,253),(177,236),(211,227),(241,212),(274,203),
              (324,196),(377,192),(420,193),(446,198),(464,205),(477,220),(477,245),(469,273),
              (449,317),(431,342),(416,362),(394,385),(365,400),(335,412),(312,418),(279,423),
              (251,423),(222,420),(195,412),(175,401),(157,388),(146,372)]
LEFT_PANEL = (.06,.35,.16,.65)


def polygon():
    px=np.asarray(OUTLINE_PX,float)
    return np.column_stack(((501-px[:,1])/146,(330-px[:,0])/146))


def roi_mask(shape,origin,res,poly):
    r,c=np.indices(shape)
    x,y=origin[0]+(c+.5)*res,origin[1]+(r+.5)*res
    roi=np.zeros(shape,bool)
    contour=poly.astype("f4")
    nearby=(x>=poly[:,0].min())&(x<=poly[:,0].max())&(y>=poly[:,1].min())&(y<=poly[:,1].max())
    for j,i in zip(*np.nonzero(nearby)):
        roi[j,i]=cv2.pointPolygonTest(contour,(float(x[j,i]),float(y[j,i])),False)>=0
    return roi


def membership(uv,boxes):
    out=np.zeros(len(uv),bool)
    for x0,y0,x1,y1 in boxes:
        out |= (uv[:,0]>=x0)&(uv[:,0]<x1)&(uv[:,1]>=y0)&(uv[:,1]<y1)
    return out


def depth_states(run,results,traj,start,stop):
    meta,anchors,rot,_=planar_metadata(run,traj)
    pairs,wheels,gyro=recorded_inputs(run,meta,rot)
    lookup=PoseLookup(anchors,wheels,gyro)
    states=[]
    with np.load(results/"perception/snapshots.npz",allow_pickle=False) as z:
        origin=np.array([float(z["x_min"]),float(z["y_min"])])
        res=float(z["resolution"])
        for i in np.argsort(z["sampled_at"]):
            cap,t,gen=int(z["capture_id"][i]),float(z["sampled_at"][i]),int(z["camera_generation"][i])
            if not start<=cap<=stop or gen!=meta["camera_generation"] or cap not in pairs:
                continue
            state=lookup.at_depth(pairs[cap],t,cap,"propagate")
            if state is not None:
                ep,p,src=state
                states.append((cap,pairs[cap].depth_host,ep,p,src,z["grid"][i].copy()))
    if not states or states[-1][0]!=stop:
        raise ValueError("focus has no depth pose")
    return states,meta,pairs,origin,res


def original_endpoints(run,states,origin,res,roi,poly,meta,pairs):
    folder,records,mounts,_=pc._read_depth_index(run)
    events=pc.archive_events(run)
    gen=meta["camera_generation"]
    cache=(folder,records,mounts,events,gen,pairs)
    observations=sorted((stamp,pc.person_boxes_for(e)) for (g,stamp),e in events["targets"].items()
                        if g==gen and pc.person_boxes_for(e))
    focus=states[-1][3]
    h,w=roi.shape
    data={}; all_floor=np.zeros((h,w),int); focus_floor=None
    for state in states:
        cap,t,_,pose,_,g=state
        ri,ci,xyz,uv,box_match,nboxes,depth_uv,depth=sampled_obstacles(run,state,cache)
        here=tf(tf(xyz[:,:2],pose),focus,True)
        dest=np.floor((here-origin)/res).astype(int)
        valid=(dest[:,0]>=0)&(dest[:,0]<w)&(dest[:,1]>=0)&(dest[:,1]<h)
        row_ok=np.zeros(len(xyz),bool)
        row_ok[valid]=roi[dest[valid,1],dest[valid,0]]
        key=(gen,pairs[cap].pair_host)
        ref,boxes=(min(observations,key=lambda it:abs(it[0]-key[1])) if observations else (None,[]))
        close=ref is not None and abs(ref-key[1])<=.10
        near_box=(membership(uv,boxes) if close else np.zeros(len(uv),bool))
        src_index=ri*w+ci
        order=np.argsort(src_index)
        stud=src_index[order]
        # Reconstruct actual sampled floor returns, separately from obstacle endpoint heights.
        binding=records[key][0]["camera_binding"]; mount=mounts[(gen,binding["device"]["serial"])]
        geom=pc.camera_geometry(binding,depth.shape); step,_,_,rays=pc._sample_rays(geom)
        d=depth[::step,::step]*.001; p=pc.to_base(rays*d[...,None],mount)
        isfloor=((d>=pc._MIN_DEPTH_MM*.001)&(d<=mount.get("max_ground_depth_m",4.))&
                 (p[:,:,2]>=-mount.get("max_ground_below_m",.08))&(p[:,:,2]<=mount.get("max_ground_height_m",.035)))
        xy=tf(tf(p[isfloor,:2],pose),focus,True)
        destfloor=np.floor((xy-origin)/res).astype(int)
        mask=(destfloor[:,0]>=0)&(destfloor[:,0]<w)&(destfloor[:,1]>=0)&(destfloor[:,1]<h)
        floor=np.bincount(destfloor[mask,1]*w+destfloor[mask,0],minlength=h*w).reshape(h,w)
        all_floor+=floor
        if cap==states[-1][0]:
            focus_floor=floor
        data[cap]=dict(state=state,xyz=xyz,here=here,dest=dest,uv=uv,pix=depth_uv,exact=box_match,
                       near=near_box,box_count=nboxes,box_dt=(ref-key[1] if close else None),
                       order=order,stud=stud,in_roi=row_ok,depth=depth,grid=g)
    return data,all_floor,focus_floor


def categorize(current,endpoint_hit,square_hit):
    if current==1:
        return "current_measured"
    if endpoint_hit:
        return "retained_historical_endpoint"
    if square_hit:
        return "source_square_only"
    return "two_raster_expansion_only"


def audit(run,results,traj,start=1574,stop=1851,ttl=5.):
    states,meta,pairs,origin,res=depth_states(run,results,traj,start,stop)
    _,now,epoch,pose,_,current=states[-1]
    states=[s for s in states if s[2]==epoch]
    if now-states[0][1]<ttl:
        raise ValueError("requested span does not cover the displayed history TTL")
    hist=HistoryMap(res,ttl,18.)
    for cid,t,e,p,_,g in states:
        hist.update(t,p,g,origin,e)
    merged=hist.view(now,pose,current.shape,origin)
    poly=polygon(); roi=roi_mask(current.shape,origin,res,poly)
    dat,all_floor,focus_floor=original_endpoints(run,states,origin,res,roi,poly,meta,pairs)
    at_cap={s[1]:s[0] for s in states}; world_zero=np.zeros(2)
    w=current.shape[1]; n=hist.side
    world_sources={}; source_polys={}; src_object_ids=defaultdict(set)
    def raw_for_world(wj,wi):
        key=(wj,wi)
        if key not in world_sources:
            idx=(wj%n,wi%n); ts=hist._times[idx]
            if ts<now-ttl or hist._codes[idx]!=1:
                world_sources[key]=[]
            else:
                cid=at_cap[ts]; ss=dat[cid]["state"]
                local_tile=tf(cell(wj,wi,world_zero,res),ss[3],True)
                raw=[(cid,sj,si) for sj,si,_ in hits(local_tile,origin,res)
                     if 0<=sj<ss[5].shape[0] and 0<=si<w and ss[5][sj,si]==1]
                if not raw: raise ValueError("no original source for retained world occupancy")
                world_sources[key]=raw
        return world_sources[key]
    def source_info(cid,sj,si):
        key=(cid,sj,si)
        if key not in source_polys:
            d=dat[cid]; p=d["state"][3]
            f=tf(tf(cell(sj,si,origin,res),p),pose,True)
            lo,hi=np.searchsorted(d["stud"],[sj*w+si,sj*w+si+1])
            ids=d["order"][lo:hi]
            if not len(ids):raise ValueError("no measured source point in occupied cell")
            source_polys[key]=f,ids
        return source_polys[key]
    cells=[]; counts=Counter(); retained_direct=defaultdict(set)
    for j,i in zip(*np.nonzero(roi)):
        j,i=int(j),int(i)
        raw,old=int(current[j,i]),int(merged[j,i])
        entry=dict(rc=[j,i],current=raw,history=old,focus_floor_returns=int(focus_floor[j,i]),
                   span_floor_returns=int(all_floor[j,i]))
        if old==1:
            rect=cell(j,i,origin,res)
            sources={(stop,j,i)} if raw==1 else {s for wj,wi,_ in hits(tf(rect,pose),world_zero,res)
                                                 for s in raw_for_world(wj,wi)}
            if not sources:
                raise ValueError(f"missing provenance for cell {(j,i)}")
            direct=set(); touching=[]; raw_hits=[]
            for cid,sj,si in sorted(sources):
                p,ids=source_info(cid,sj,si); d=dat[cid]
                mask=(d["dest"][ids,0]==i)&(d["dest"][ids,1]==j)
                inside=ids[mask].tolist()
                src_object_ids[cid].update(ids.tolist())
                if area_intersection(rect,p)>1e-9:touching.append((cid,sj,si))
                if inside:raw_hits.append(dict(cap=cid,src_rc=[sj,si],returns=len(inside)))
                direct.update((cid,idx) for idx in inside)
                retained_direct[cid].update(inside)
            klass=categorize(raw,bool(direct),bool(touching)); counts[klass]+=1
            heights=[float(dat[cid]["xyz"][ind,2]) for cid,ind in direct]
            entry.update(kind=klass,contributors=[list(s) for s in sorted(sources)],
                         direct_square_support=[list(s) for s in touching],direct_returns=raw_hits,
                         direct_point_count=len(direct),
                         source_height_min_median_max_m=np.percentile(heights,[0,50,100]).tolist() if heights else [],
                         inside_same_cap_person_box=sum(bool(dat[cid]["exact"][ind]) for cid,ind in direct),
                         inside_nearby_person_box=sum(bool(dat[cid]["near"][ind]) for cid,ind in direct))
        cells.append(entry)
    def grouped(g):return {v:int((g[roi]==k).sum()) for v,k in (("occupied",1),("free",0),("unknown",-1))}
    details=[]
    for cid,d in dat.items():
        ix=np.flatnonzero(d["in_roi"]); retained_ids=np.array(sorted(src_object_ids[cid]),int)
        subset={int(x) for x in ix}&set(retained_ids.tolist()); subst=np.array(sorted(subset),int)
        direct=np.array(sorted(retained_direct[cid]),int)
        heights=d["xyz"][ix,2]
        if len(ix):
            distinct=np.unique(d["dest"][ix],axis=0)
        else:distinct=np.empty((0,2))
        details.append(dict(cap=cid,age_s=now-d["state"][1],within_history_ttl=now-d["state"][1]<=ttl,
                            pose_source=d["state"][4],projected_original_endpoints=len(ix),distinct_cells=len(distinct),
                            retained_source_points_in_region=len(subst),all_supporting_endpoints=len(retained_ids),
                            direct_retained_points=len(direct),direct_retained_inside_same_box=int(d["exact"][direct].sum()),
                            direct_retained_inside_nearby_box=int(d["near"][direct].sum()),
                            same_cap_detector_boxes=d["box_count"],inside_same_cap_person_box=int(d["exact"][ix].sum()),
                            nearest_box_dt_s=d["box_dt"],inside_nearby_person_box=int(d["near"][ix].sum()),
                            height_p05_p50_p95_m=(np.percentile(heights,[5,50,95]).tolist() if len(ix) else []),
                            height_le_10cm=int((heights<=.10).sum()),height_10cm_to_50cm=int(((heights>.10)&(heights<=.50)).sum()),
                            height_over_50cm=int((heights>.50).sum())))
    near=f"{stop} 旧图蓝圈为人工数字化边界，约一个原图栅格的不确定性；取格心在多边形内。"
    focus=dat[stop]
    checks={}
    for name,mask in (("same_capture_person_box",focus["exact"]),("left_fixture_image_sample",membership(focus["uv"],[LEFT_PANEL]))):
        ix=np.flatnonzero(mask)
        dest=np.unique(focus["dest"][ix],axis=0)
        checks[name]=dict(returns=len(ix),occupied_cells=len(dest),all_retained=bool(np.all(merged[dest[:,1],dest[:,0]]==1)),
                          outside_roi=int((~roi[dest[:,1],dest[:,0]]).sum()))
    mask_u8=roi.astype(np.uint8); kernel=np.ones((3,3),np.uint8)
    boundary_range={k:{"all_cells":int(m.sum()),"old_occupied":int(((merged==1)&m).sum())} for k,m in
                    (("one_cell_inside",cv2.erode(mask_u8,kernel).astype(bool)),("one_cell_outside",cv2.dilate(mask_u8,kernel).astype(bool)))}
    report=dict(cap=stop,first_cap=start,ttl_s=ttl,scope=near,source_run=run.name,
                polygon_display_px=OUTLINE_PX,polygon_base_xy_m=poly.tolist(),
                display_axis="right-positive = -base_y; forward = base_x",resolution=res,origin=origin.tolist(),
                supported_source_caps=[s[0] for s in states],region_cells=int(roi.sum()),
                current_counts=grouped(current),history_counts=grouped(merged),occupied_provenance=dict(counts),
                retained_current_occupied_outside=int(((~roi)&(current==1)&(merged==1)).sum()),
                current_positive_controls=checks,left_fixture_sample_uv=list(LEFT_PANEL),
                one_cell_boundary_sensitivity=boundary_range,
                exact_and_near_box="nearby uses nearest available detector observation within 100 ms over image coordinates; no per-pixel instance segmentation or motion warp",
                per_frame=details,per_cell=cells,
                meanings={"current_measured":"occupied endpoint from current registered depth",
                          "retained_historical_endpoint":"original endpoint from a retained source falls in this query cell after one pose transform",
                          "source_square_only":"a retained original occupied cell intersects the query, its actual measured endpoints fall outside",
                          "two_raster_expansion_only":"the intermediate world-cell link marks this query occupied, but none of its retained original occupied squares overlaps the query"},
                limits="grid centres select the polygon. Conditional on projected axle poses and mount. A 2D detector box is not instance segmentation. Height alone does not establish floor or moving/static identity. Old endpoints do not establish current occupancy. Unobserved space is not free.")
    return report,dat,roi,merged,current,src_object_ids,meta["camera_generation"]


def plots(run,results,out,report,dat,roi,merged,current,support,gen):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch,Rectangle
    from attue.vio_map_view import table
    for font in (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),Path("C:/Windows/Fonts/msyh.ttc")):
        if font.exists():
            font_manager.fontManager.addfont(str(font))
            plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
            break
    plt.rcParams["axes.unicode_minus"]=False
    cap=report["cap"]; res=report["resolution"]; ox,oy=report["origin"]
    basepoly=np.array(report["polygon_base_xy_m"]+[report["polygon_base_xy_m"][0]])
    focus=next(r for r in table(results/"perception/frames.csv") if int(r["capture_id"])==cap and int(r["camera_generation"])==gen)
    target=np.array(json.loads(focus["target_xy"])); bbox=json.loads(focus["target_bbox"])
    body=json_file(results/"local/summary.json")["footprint_m"]
    colors=["#b8c2ca","#fffbed","#774835","#438a96","#d8ab70","#ead6bd","#d9e6df"]
    evid=np.where(merged==1,2,np.where(merged==0,1,0))
    evid[(roi)&(current==-1)&(merged==0)]=6
    for cell_row in report["per_cell"]:
        if cell_row["history"]==1:
            evid[tuple(cell_row["rc"])]=dict(current_measured=2,retained_historical_endpoint=3,
                                             source_square_only=4,two_raster_expansion_only=5)[cell_row["kind"]]
    ymax=oy+current.shape[0]*res; xmax=ox+current.shape[1]*res
    fig,axes=plt.subplots(1,3,figsize=(15,5.6),constrained_layout=False,
                          gridspec_kw={"width_ratios":[1.05,1,1]})
    fig.subplots_adjust(left=.025,right=.974,wspace=.2,top=.82,bottom=.23)
    fig.suptitle(f"CAP {cap}　｜　蓝圈内的停车证据来自哪里？",fontsize=18,fontweight="bold",y=.97)
    photo=image_at(run,cap,gen); h,w=photo.shape; axes[0].imshow(photo,cmap="gray",vmin=0,vmax=255)
    x0,y0,x1,y1=bbox; axes[0].add_patch(Rectangle((x0*w,y0*h),(x1-x0)*w,(y1-y0)*h,ec="#4dead2",fc="none",lw=2))
    x0,y0,x1,y1=LEFT_PANEL;axes[0].add_patch(Rectangle((x0*w,y0*h),(x1-x0)*w,(y1-y0)*h,ec="#dca95d",fc="none",lw=1.6))
    axes[0].set_title("同 CAP 实拍与目标框",fontsize=12); axes[0].axis("off")
    for i,ax in enumerate(axes[1:]):
        codes=np.where(merged==1,2,np.where(merged==0,1,0)) if i==0 else evid
        ax.imshow(codes[::-1].T,origin="lower",extent=(-ymax,-oy,ox,xmax),cmap=ListedColormap(colors),
                  vmin=0,vmax=len(colors)-1,interpolation="nearest")
        ax.plot(-basepoly[:,1],basepoly[:,0],c="#335dd2",lw=1.7)
        ax.add_patch(Rectangle((-body["width"]/2,-body["rear"]),body["width"],body["front"]+body["rear"],ec="#24485b",fc="none",lw=1.4))
        ax.plot(-target[1],target[0],"*",ms=11,color="#017967")
        ax.set(xlim=(-1.6,1.6),ylim=(-.3,3.0),xlabel="← 车左　　横向 (m)　　车右 →",ylabel="后轴前向 (m)")
        ax.set_title(["旧图　5 秒历史投影","纠正图　圈内按原始证据区分"][i],fontsize=12)
    labels=["未知","观测空地","实拍当帧占据／圈外原占据","历史端点落入本格","仅原占据格边缘接触","仅二次栅格投影扩张","历史可见空地"]
    fig.legend(handles=[Patch(fc=c,ec="#aaa" if i==1 else "none",label=s) for i,(c,s) in enumerate(zip(colors,labels))],
               loc="lower center",bbox_to_anchor=(.53,.075),fontsize=8.8,ncol=4,frameon=False)
    fig.text(.5,.018,"蓝线按现场标注数字化，约一格边界误差。实拍黄框为左侧立面抽样。圈内青色代表过去测到的点，不能证明现在仍有障碍。",ha="center",fontsize=9.5)
    fig.savefig(out/"region.png",dpi=145);plt.close(fig)
    # The previous window only contains seven or so active depth observations.
    # Show selected source crops, favouring high point counts and exact archived gray when present.
    candidates=[r for r in report["per_frame"] if r["within_history_ttl"] and r["projected_original_endpoints"]]
    chosen=sorted(sorted(candidates,key=lambda r:-r["projected_original_endpoints"])[:4],key=lambda r:r["cap"])
    if not chosen:return
    f,panels=plt.subplots(2,2,figsize=(10.4,6.8),constrained_layout=True)
    for a in panels.ravel():a.axis("off")
    for ax,rec in zip(panels.ravel(),chosen):
        cid=rec["cap"]; d=dat[cid]; mask=d["in_roi"]
        try:
            image=image_at(run,cid,gen)
            ax.imshow(image,cmap="gray",vmin=0,vmax=255)
            uv=d["uv"][mask]*[image.shape[1],image.shape[0]]
            typ="同 CAP 灰度实拍"
        except ValueError:
            image=np.ma.masked_equal(d["depth"],0)*.001
            ax.imshow(image,cmap="cividis",vmin=.20,vmax=4.5)
            uv=d["pix"][mask];typ="同 CAP 配准深度"
        # Leave the original subject visible. The numeric tally uses every sample.
        sample=uv[np.linspace(0,len(uv)-1,min(330,len(uv)),dtype=int)]
        ax.scatter(sample[:,0],sample[:,1],facecolor="none",ec="#f95b43",s=9,lw=.65)
        ax.set_title(f"CAP {cid}　{typ}　圈内端点 {len(uv)}",fontsize=11)
    f.suptitle("哪些原始像素被投到了 CAP1851 的蓝圈里？",fontsize=15,fontweight="bold")
    f.savefig(out/"source-pixels.png",dpi=145);plt.close(f)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("run","results","trajectory"):parser.add_argument(name,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    report,dat,roi,merged,current,support,gen=audit(args.run,args.results,args.trajectory)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"audit.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    plots(args.run,args.results,args.output,report,dat,roi,merged,current,support,gen)
    for key in ("region_cells","current_counts","history_counts","occupied_provenance","retained_current_occupied_outside"):print(key,report[key])
    for r in report["per_frame"]:
        if r["projected_original_endpoints"]:
            print("CAP",r["cap"],"points",r["projected_original_endpoints"],"retained",r["retained_source_points_in_region"],
                  "samebox",r["inside_same_cap_person_box"],"nearbox",r["inside_nearby_person_box"],"h",r["height_p05_p50_p95_m"])


if __name__=="__main__":
    main()
